from __future__ import annotations

import threading
import time
import uuid
from types import MappingProxyType

from ..errors import ValidationError
from ..observation.events import Journal
from ..types import (
    CommandPlan,
    Event,
    Exhaustion,
    Lifecycle,
    Permit,
    PlanResult,
    PoolSnapshot,
    PoolSpec,
    QuerySnapshot,
    QuerySpec,
    Reason,
    Settlement,
    freeze,
)
from .lifecycle import Account


class Pool:
    """Authoritative ledger; no backend, policy, or I/O calls under its lock."""

    def __init__(self, spec: PoolSpec):
        if (
            not isinstance(spec.pool_id, str)
            or not spec.pool_id
            or not spec.backend_id
            or type(spec.total_budget) is not int
            or spec.total_budget < 0
        ):
            raise ValidationError("invalid pool specification")
        if type(spec.event_capacity) is not int or spec.event_capacity < 8:
            raise ValidationError("event_capacity must be at least 8")
        self.spec = spec
        self.lock = threading.RLock()
        self.journal = Journal(spec.event_capacity)
        self.queries: dict[str, Account] = {}
        self.free = spec.total_budget
        self.spent = 0
        self.flight = 0
        self.allocated = 0
        self.version = 0
        self.sequence = 0
        self.closed = False
        self.pending_cleanup: set[str] = set()
        self.permits: dict[str, Permit] = {}
        self.receipts: dict[str, tuple[object, Settlement]] = {}
        self.plans: dict[str, tuple[CommandPlan, PlanResult]] = {}
        self.generation = uuid.uuid4().hex
        self._permit_sequence = 0
        self.emit("pool_created", total_budget=spec.total_budget)

    def emit(self, kind: str, query_id: str | None = None, **payload: object) -> None:
        self._emit_immutable(
            kind, query_id, **{key: freeze(value) for key, value in payload.items()}
        )

    def _emit_immutable(self, kind: str, query_id: str | None = None, **payload: object) -> None:
        """Internal path for validated scalars/tuples; serialized by the pool lock.

        Construction may also emit before the Pool is published to other threads.
        Generic control payloads still pass through emit()/freeze(). Token events
        reuse already validated immutable fields, without repeatedly copying them.
        """
        self.sequence += 1
        self.journal.append(
            Event(
                self.sequence,
                kind,
                self.spec.pool_id,
                query_id,
                self.version,
                time.monotonic_ns(),
                MappingProxyType(payload),
            )
        )

    def add(self, spec: QuerySpec) -> None:
        with self.lock:
            if (
                self.closed
                or not isinstance(spec.query_id, str)
                or not spec.query_id
                or spec.pool_id != self.spec.pool_id
            ):
                raise ValidationError("invalid query registration")
            if (
                spec.query_id in self.queries
                or type(spec.hard_cap) is not int
                or spec.hard_cap <= 0
            ):
                raise ValidationError("duplicate query or invalid hard cap")
            if not isinstance(spec.on_exhaustion, Exhaustion):
                raise ValidationError("on_exhaustion must be an Exhaustion enum")
            self.queries[spec.query_id] = Account(spec)
            self.version += 1
            self.emit("query_added", spec.query_id, hard_cap=spec.hard_cap)

    def query(self, query_id: str) -> Account:
        try:
            return self.queries[query_id]
        except KeyError as exc:
            raise ValidationError(f"unknown query in pool: {query_id}") from exc

    def snapshot(self) -> PoolSnapshot:
        with self.lock:
            return PoolSnapshot(
                self.spec.pool_id,
                self.spec.backend_id,
                self.spec.total_budget,
                self.spent,
                self.flight,
                self.free,
                self.version,
                self.sequence,
                self.closed,
                MappingProxyType({k: q.snapshot() for k, q in self.queries.items()}),
                self.generation,
            )

    def finish(self, query_id: str, reason: Reason) -> None:
        if not isinstance(reason, Reason):
            raise ValidationError("finish reason must be a Reason enum")
        with self.lock:
            q = self.query(query_id)
            if q.lifecycle is not Lifecycle.OPEN:
                return
            before = q.snapshot()
            q.lifecycle, q.reason = Lifecycle.CLOSING, reason
            self.version += 1
            self.emit("query_closing", query_id, reason=reason.value, in_flight=q.in_flight)
            if not q.in_flight:
                self.finalize(q)
            self.transition(before, q)
            self.check_fast(q)

    def finalize(self, q: Account) -> None:
        assert q.lifecycle is Lifecycle.CLOSING and not q.in_flight
        recycled = q.remaining
        self.free += recycled
        self.allocated -= recycled
        q.remaining = 0
        q.lifecycle = Lifecycle.TERMINAL
        self.pending_cleanup.add(q.spec.query_id)
        self.version += 1
        self.emit(
            "query_terminal",
            q.spec.query_id,
            reason=q.reason.value if q.reason else None,
            recycled=recycled,
        )

    def transition(self, before: QuerySnapshot, q: Account) -> None:
        # Reserve/settle already describe ordinary in-flight changes. Emit a separate
        # execution_state only for a control/blocking transition, or a blocked drain.
        if (
            before.status == "ready"
            and q.lifecycle is Lifecycle.OPEN
            and q.remaining > 0
            and not q.held
        ):
            return
        after = q.snapshot()
        if (before.status, before.blockers, before.quiescent) != (
            after.status,
            after.blockers,
            after.quiescent,
        ):
            self.emit(
                "execution_state",
                q.spec.query_id,
                status=after.status,
                blockers=tuple(sorted(b.value for b in after.blockers)),
                quiescent=after.quiescent,
                remaining=q.remaining,
                in_flight=q.in_flight,
                consumed=q.consumed,
            )

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.version += 1
            for qid in self.queries:
                self.finish(qid, Reason.POOL_CLOSED)
            self.emit("pool_closed")

    def check_fast(self, q: Account) -> None:
        assert min(self.free, self.flight, self.spent, self.allocated) >= 0
        assert self.free + self.flight + self.spent + self.allocated == self.spec.total_budget
        assert min(q.remaining, q.in_flight, q.consumed) >= 0
        assert q.remaining + q.in_flight + q.consumed <= q.spec.hard_cap

    def assert_invariants(self) -> None:
        with self.lock:
            assert self.flight == sum(q.in_flight for q in self.queries.values())
            assert self.spent == sum(q.consumed for q in self.queries.values())
            assert self.allocated == sum(q.remaining for q in self.queries.values())
            assert self.flight == len(self.permits)
            for q in self.queries.values():
                self.check_fast(q)
                if q.lifecycle is Lifecycle.TERMINAL:
                    assert q.in_flight == q.remaining == 0
