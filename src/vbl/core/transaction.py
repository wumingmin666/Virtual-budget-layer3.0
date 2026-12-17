from __future__ import annotations

import copy

from ..errors import ConflictError, ValidationError
from ..types import (
    CommandPlan,
    Finish,
    Grant,
    Hold,
    Lifecycle,
    Operation,
    PlanResult,
    PlanStatus,
    Reason,
    Reclaim,
    Resume,
    Transfer,
)
from .ledger import Pool
from .lifecycle import Account


def check_grant(account: Account, amount: int) -> None:
    if account.consumed + account.in_flight + account.remaining + amount > account.spec.hard_cap:
        raise ValidationError("query hard cap exceeded")


def apply(pool: Pool, plan: CommandPlan) -> PlanResult:
    with pool.lock:
        if (
            not isinstance(plan.plan_id, str)
            or not plan.plan_id
            or plan.pool_id != pool.spec.pool_id
        ):
            raise ValidationError("invalid plan identity")
        if plan.plan_id in pool.plans:
            original, result = pool.plans[plan.plan_id]
            if original == plan:
                return result
            return PlanResult(
                plan.plan_id,
                PlanStatus.CONFLICT,
                pool.version,
                pool.sequence,
                "plan ID payload mismatch",
            )
        status = PlanStatus.REJECTED
        reason = None
        projected: dict[str, Account] = {}
        free = pool.free

        def target(query_id: str) -> Account:
            if query_id not in pool.queries:
                raise ValidationError(f"unknown or cross-pool query: {query_id}")
            if query_id not in projected:
                projected[query_id] = copy.copy(pool.queries[query_id])
            q = projected[query_id]
            if q.lifecycle is not Lifecycle.OPEN:
                raise ValidationError(f"query is closing or terminal: {query_id}")
            return q

        try:
            if plan.expected_generation is not None and plan.expected_generation != pool.generation:
                raise ConflictError("pool generation mismatch")
            if (
                plan.expected_event_sequence is not None
                and plan.expected_event_sequence != pool.sequence
            ):
                raise ConflictError("decision snapshot changed")
            if pool.closed or not plan.operations:
                raise ValidationError("pool closed or empty plan")
            if type(plan.expected_control_version) is not int:
                raise ValidationError("control version must be an integer")
            if plan.expected_control_version != pool.version:
                raise ConflictError("control version mismatch")
            for qid, consumed in plan.expected_consumed.items():
                if type(consumed) is not int or consumed < 0:
                    raise ValidationError("expected consumption must be a nonnegative integer")
                if target(qid).consumed != consumed:
                    raise ConflictError(f"consumed precondition failed: {qid}")
            for op in plan.operations:
                if isinstance(op, (Grant, Reclaim, Transfer)):
                    if type(op.amount) is not int or op.amount <= 0:
                        raise ValidationError("amount must be a positive integer")
                if isinstance(op, Grant):
                    q = target(op.query_id)
                    if op.amount > free:
                        raise ValidationError("insufficient unallocated budget")
                    check_grant(q, op.amount)
                    q.has_received_credit = True
                    q.remaining += op.amount
                    free -= op.amount
                elif isinstance(op, Reclaim):
                    q = target(op.query_id)
                    if op.amount > q.remaining:
                        raise ValidationError("cannot reclaim reserved or spent tokens")
                    q.remaining -= op.amount
                    free += op.amount
                elif isinstance(op, Transfer):
                    q = target(op.source)
                    to = target(op.target)
                    if op.source == op.target or op.amount > q.remaining:
                        raise ValidationError("invalid transfer")
                    q.remaining -= op.amount
                    check_grant(to, op.amount)
                    to.has_received_credit = True
                    to.remaining += op.amount
                elif isinstance(op, Hold):
                    target(op.query_id).held = True
                elif isinstance(op, Resume):
                    target(op.query_id).held = False
                elif isinstance(op, Finish):
                    if not isinstance(op.reason, Reason):
                        raise ValidationError("invalid finish reason")
                    q = target(op.query_id)
                    q.lifecycle = Lifecycle.CLOSING
                    q.reason = op.reason
                else:
                    raise ValidationError("unsupported operation")
        except ConflictError as exc:
            status, reason = PlanStatus.CONFLICT, str(exc)
        except ValidationError as exc:
            reason = str(exc)
        else:
            before = {k: pool.queries[k].snapshot() for k in projected}
            delta = pool.free - free
            pool.queries.update(projected)
            pool.free = free
            pool.allocated += delta
            pool.version += 1
            pool.emit(
                "plan_applied",
                plan_id=plan.plan_id,
                operations=tuple(_op_payload(op) for op in plan.operations),
            )
            for qid, q in projected.items():
                if q.lifecycle is Lifecycle.CLOSING and not q.in_flight:
                    pool.finalize(q)
                pool.transition(before[qid], q)
                pool.check_fast(q)
            status = PlanStatus.APPLIED
        result = PlanResult(plan.plan_id, status, pool.version, pool.sequence, reason)
        pool.plans[plan.plan_id] = (plan, result)
        return result


def _op_payload(op: Operation) -> dict[str, object]:
    from dataclasses import fields

    return {"kind": type(op).__name__, **{f.name: getattr(op, f.name) for f in fields(op)}}
