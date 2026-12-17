from __future__ import annotations

from collections.abc import Callable

from ..errors import ConflictError, ValidationError
from ..types import (
    Blocked,
    Closed,
    Lifecycle,
    Observation,
    Permit,
    QuerySnapshot,
    Reason,
    Settlement,
    freeze,
)
from .ledger import Pool


class BudgetGate:
    def __init__(self, query_pool: Callable[[str], Pool], by_pool: Callable[[str], Pool]):
        self._query_pool = query_pool
        self._pool = by_pool

    def query_snapshot(self, query_id: str) -> QuerySnapshot:
        pool = self._query_pool(query_id)
        with pool.lock:
            return pool.query(query_id).snapshot()

    def is_eligible(self, query_id: str) -> bool:
        """Cheap eligibility hint, never a substitute for atomic reserve()."""
        pool = self._query_pool(query_id)
        with pool.lock:
            return pool.query(query_id).eligible

    def reserve(self, query_id: str, requested: int = 1) -> Permit | Blocked | Closed:
        return reserve(self._query_pool(query_id), query_id, requested)

    def settle(
        self,
        permit_id: str,
        accepted_tokens: int,
        observation: Observation | None = None,
        terminal_reason: Reason | None = None,
    ) -> Settlement:
        return settle(
            self._pool(permit_id.rsplit(":", 1)[0]),
            permit_id,
            accepted_tokens,
            observation if observation is not None else Observation(),
            terminal_reason,
        )

    def refund(self, permit_id: str, reason: str) -> Settlement:
        return settle(
            self._pool(permit_id.rsplit(":", 1)[0]), permit_id, 0, Observation(), None, reason
        )

    def finish(self, query_id: str, reason: Reason) -> None:
        self._query_pool(query_id).finish(query_id, reason)


def reserve(pool: Pool, query_id: str, requested: int) -> Permit | Blocked | Closed:
    if type(requested) is not int or requested != 1:
        raise ValidationError("v0.3 permits authorize exactly one output token")
    with pool.lock:
        q = pool.query(query_id)
        if q.lifecycle is not Lifecycle.OPEN:
            return Closed(query_id, q.reason)
        if q.in_flight:
            return Blocked(query_id, q.snapshot().blockers, q.in_flight)
        if q.consumed == q.spec.hard_cap:
            pool.finish(query_id, Reason.HARD_CAP)
            return Closed(query_id, q.reason)
        if q.finish_on_empty:
            pool.finish(query_id, Reason.BUDGET)
            return Closed(query_id, q.reason)
        if q.held or not q.remaining:
            return Blocked(query_id, q.snapshot().blockers, 0)
        # The reservation event covers ordinary in-flight changes. Only emit
        # an additional state change when the last unit of credit is reserved.
        before = q.snapshot() if q.remaining == 1 else None
        q.remaining -= 1
        q.in_flight += 1
        pool.allocated -= 1
        pool.flight += 1
        pool._permit_sequence += 1
        permit = Permit(f"{pool.spec.pool_id}:{pool.generation}-{pool._permit_sequence}", query_id)
        pool.permits[permit.permit_id] = permit
        pool._emit_immutable(
            "permit_reserved",
            query_id,
            permit_id=permit.permit_id,
            authorized=1,
            remaining=q.remaining,
            in_flight=q.in_flight,
            consumed=q.consumed,
        )
        if before is not None:
            pool.transition(before, q)
        pool.check_fast(q)
        return permit


def settle(
    pool: Pool,
    permit_id: str,
    committed: int,
    observation: Observation,
    terminal_reason: Reason | None,
    refund_reason: str | None = None,
) -> Settlement:
    payload = (committed, observation, terminal_reason, refund_reason)
    with pool.lock:
        # Validate before equality checks (in Python, True compares equal to 1).
        if not isinstance(observation, Observation):
            raise ValidationError("invalid observation")
        if type(committed) is not int or committed not in (0, 1):
            raise ValidationError("accepted token count must be zero or one")
        if len(observation.token_ids) != committed:
            raise ValidationError("exact accepted token IDs are required")
        if any(type(token) is not int or token < 0 for token in observation.token_ids):
            raise ValidationError("token IDs must be non-negative integers")
        if terminal_reason is not None and not isinstance(terminal_reason, Reason):
            raise ValidationError("invalid terminal reason")
        if permit_id in pool.receipts:
            previous, result = pool.receipts[permit_id]
            if previous != payload:
                raise ConflictError("permit already settled with different content")
            return result
        if permit_id not in pool.permits:
            raise ValidationError("unknown permit")
        permit = pool.permits.pop(permit_id)
        q = pool.query(permit.query_id)
        ordinary = (
            q.lifecycle is Lifecycle.OPEN
            and not q.held
            and q.remaining > 0
            and terminal_reason is None
            and q.consumed + committed < q.spec.hard_cap
        )
        before = None if ordinary else q.snapshot()
        q.in_flight -= 1
        pool.flight -= 1
        q.consumed += committed
        pool.spent += committed
        q.remaining += 1 - committed
        pool.allocated += 1 - committed
        pool._emit_immutable(
            "tokens_committed" if committed else "permit_refunded",
            q.spec.query_id,
            permit_id=permit_id,
            token_count=committed,
            token_ids=observation.token_ids,
            text_delta=freeze(observation.text_delta),
            refunded=1 - committed,
            refund_reason=freeze(refund_reason),
            remaining=q.remaining,
            in_flight=q.in_flight,
            consumed=q.consumed,
        )
        # A confirmed EOS at the execution boundary wins over a simultaneous cutoff.
        if terminal_reason is Reason.EOS or (
            terminal_reason is not None and q.lifecycle is Lifecycle.OPEN
        ):
            q.lifecycle, q.reason = Lifecycle.CLOSING, terminal_reason
        elif q.lifecycle is Lifecycle.OPEN and q.consumed == q.spec.hard_cap:
            q.lifecycle, q.reason = Lifecycle.CLOSING, Reason.HARD_CAP
        if q.lifecycle is Lifecycle.CLOSING and not q.in_flight:
            pool.finalize(q)
        if before is not None:
            pool.transition(before, q)
        pool.check_fast(q)
        result = Settlement(permit_id, committed, 1 - committed, q.snapshot())
        pool.receipts[permit_id] = (payload, result)
        return result
