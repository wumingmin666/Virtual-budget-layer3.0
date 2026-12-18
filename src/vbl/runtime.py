from __future__ import annotations

import threading
from collections.abc import Sequence
from types import MappingProxyType
from uuid import uuid4

from .backends.base import BackendAdapter, BackendCapabilities, GenerationResult
from .core.gate import BudgetGate
from .core.ledger import Pool
from .core.transaction import apply as submit_plan
from .errors import CapabilityError, ConflictError, PlanRejected, ValidationError
from .models.features import FeatureBatch, FeatureRequest
from .observation.events import Subscription
from .types import (
    Blocker,
    CommandPlan,
    Lifecycle,
    Operation,
    PlanResult,
    PlanStatus,
    PoolSnapshot,
    PoolSpec,
    QuerySnapshot,
    QuerySpec,
    Reason,
    TokenCounts,
)


class VBLRuntime:
    """Thread-safe control port. Backend operations are serialized by instance."""

    def __init__(self, backend: BackendAdapter | None = None) -> None:
        self._pools: dict[str, Pool] = {}
        self._queries: dict[str, str] = {}
        self._backends: dict[str, BackendAdapter] = {}
        self._backend_locks: dict[str, threading.RLock] = {}
        self._attached: set[str] = set()
        self._results: dict[str, GenerationResult] = {}
        self._lock = threading.RLock()
        self.gate = BudgetGate(self._query_pool, self._pool)
        self._closed = False
        if backend is not None:
            self.register_backend("default", backend)

    def __enter__(self) -> VBLRuntime:
        return self

    def __exit__(self, *args: object) -> None:
        self.shutdown()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValidationError("runtime is shut down")

    def register_backend(self, backend_id: str, adapter: BackendAdapter) -> None:
        cap = adapter.capabilities
        if not (
            cap.resident_capacity > 0
            and cap.step_level_control
            and cap.budget_wait_resume
            and cap.hold_resume
            and cap.token_ids_observable
            and cap.kv_retention == "resident"
            and cap.max_in_flight_tokens == 1
        ):
            raise CapabilityError(
                "v0.3 requires resident wait/hold and single accepted-token gating"
            )
        with self._lock:
            self._ensure_open()
            if any(backend is adapter for backend in self._backends.values()):
                raise ValidationError("backend instance already registered")
            if not isinstance(backend_id, str) or not backend_id or backend_id in self._backends:
                raise ValidationError("invalid or duplicate backend")
            self._backends[backend_id] = adapter
            self._backend_locks[backend_id] = threading.RLock()

    def backend_capabilities(self, backend_id: str = "default") -> BackendCapabilities:
        """Return the immutable capability declaration without creating a pool."""
        with self._lock:
            self._ensure_open()
            if backend_id not in self._backends:
                raise ValidationError(f"unknown backend: {backend_id}")
            return self._backends[backend_id].capabilities

    def create_pool(self, spec: PoolSpec) -> PoolSnapshot:
        with self._lock:
            self._ensure_open()
            if not isinstance(spec.pool_id, str) or not isinstance(spec.backend_id, str):
                raise ValidationError("pool and backend IDs must be strings")
            if spec.pool_id in self._pools or spec.backend_id not in self._backends:
                raise ValidationError("duplicate pool or unknown backend")
            pool = Pool(spec)
            self._pools[spec.pool_id] = pool
            return pool.snapshot()

    def _register(self, pool: Pool, spec: QuerySpec) -> None:
        if not isinstance(spec.query_id, str) or not spec.query_id:
            raise ValidationError("query ID must be a nonempty string")
        with self._lock:
            self._ensure_open()
            if spec.query_id in self._queries:
                raise ValidationError("query IDs must be unique within runtime")
            pool.add(spec)
            self._queries[spec.query_id] = spec.pool_id

    def skip_query(self, spec: QuerySpec) -> QuerySnapshot:
        """Record a zero-credit cutoff without consuming a backend slot."""
        pool = self._pool(spec.pool_id)
        with self._execution_lock(pool.spec.backend_id), self._lock, pool.lock:
            self._register(pool, spec)
            pool.finish(spec.query_id, Reason.BUDGET)
            self._results[spec.query_id] = GenerationResult(spec.query_id, (), Reason.BUDGET, 0)
            return pool.query(spec.query_id).snapshot()

    def add_query(self, spec: QuerySpec, backend_request: object) -> QuerySnapshot:
        pool = self._pool(spec.pool_id)
        with self._backend_locks[pool.spec.backend_id]:
            self._register(pool, spec)
            backend = self._backends[pool.spec.backend_id]
            try:
                backend.submit(spec.query_id, backend_request, self.gate)
                self._attached.add(spec.query_id)
            except BaseException:
                pool.finish(spec.query_id, Reason.ERROR)
                self._results[spec.query_id] = GenerationResult(spec.query_id, (), Reason.ERROR, 0)
                backend.release(spec.query_id)
                raise
            return self.gate.query_snapshot(spec.query_id)

    def apply_plan(self, plan: CommandPlan) -> PlanResult:
        return submit_plan(self._pool(plan.pool_id), plan)

    def apply(self, pool_id: str, *operations: Operation) -> PlanResult:
        """Submit immediately at the current version, raising on invalid commands."""
        pool = self._pool(pool_id)
        with pool.lock:
            plan = CommandPlan(uuid4().hex, pool_id, pool.version, operations)
            result = submit_plan(pool, plan)
        if result.status is not PlanStatus.APPLIED:
            raise PlanRejected(result.reason)
        return result

    def snapshot(self, pool_id: str) -> PoolSnapshot:
        return self._pool(pool_id).snapshot()

    def observe(
        self,
        pool_id: str,
        requests: Sequence[FeatureRequest],
        *,
        expected_snapshot: PoolSnapshot | None = None,
    ) -> FeatureBatch:
        """Read committed boundaries without granting or advancing any output."""
        self._ensure_open()
        rows = tuple(requests)
        if (
            not rows
            or any(not isinstance(r, FeatureRequest) for r in rows)
            or len({r.query_id for r in rows}) != len(rows)
        ):
            raise ValidationError("expected unique observation targets")
        pool = self._pool(pool_id)
        key = pool.spec.backend_id
        with self._execution_lock(key):
            if self._pool(pool_id) is not pool:
                raise ConflictError("pool changed")
            backend = self._backends[key]
            read = getattr(backend, "observe", None)
            if read is None or any(not backend.capabilities.supports_observation(r) for r in rows):
                raise CapabilityError(
                    backend.capabilities.observation_unavailable
                    or "backend does not support requested model features"
                )
            before = pool.snapshot()
            if expected_snapshot is not None and before != expected_snapshot:
                raise ConflictError("snapshot changed before observation")
            for row in rows:
                q = before.queries.get(row.query_id)
                if (
                    before.closed
                    or before.exhausted
                    or q is None
                    or row.query_id not in self._attached
                    or q.lifecycle is not Lifecycle.OPEN
                    or q.in_flight
                    or Blocker.POLICY_HOLD in q.blockers
                    or q.consumed >= q.hard_cap
                    or q.consumed != row.expected_consumed
                ):
                    raise ValidationError("invalid observation boundary")
            try:
                batch: FeatureBatch = read(rows)
            except BaseException:
                self.cleanup(key)
                raise
            if batch.rows != rows:
                batch.close()
                raise ValidationError("observation rows mismatch")
            if pool.snapshot() != before:
                batch.close()
                self.cleanup(key)
                raise ConflictError("snapshot changed during observation")
            return batch

    def token_counts(self, pool_id: str) -> TokenCounts:
        """Read accepted counts in O(queries), without backend locks or full results.

        Reserved/refunded tokens are not counted. The immutable copy remains valid
        after further steps; event_sequence can bound a subscription.drain().
        """
        pool = self._pool(pool_id)
        with pool.lock:
            return TokenCounts(
                pool_id,
                pool.sequence,
                MappingProxyType({qid: q.consumed for qid, q in pool.queries.items()}),
            )

    def subscribe(self, pool_id: str, *, after: int | None = None) -> Subscription:
        pool = self._pool(pool_id)
        with pool.lock:
            return Subscription(pool.journal, pool.sequence if after is None else after)

    def cancel_query(self, query_id: str) -> QuerySnapshot:
        self.gate.finish(query_id, Reason.CANCELLED)
        # Backend cleanup belongs to the execution thread, never to this control call.
        return self.gate.query_snapshot(query_id)

    def close_pool(self, pool_id: str) -> PoolSnapshot:
        self._pool(pool_id).close()
        return self.snapshot(pool_id)

    def step(self, backend_id: str = "default") -> set[str]:
        self._ensure_open()
        with self._execution_lock(backend_id):
            runnable = False
            for pool in self._backend_pools(backend_id):
                with pool.lock:
                    for q in pool.queries.values():
                        if q.finish_on_empty:
                            pool.finish(q.spec.query_id, Reason.BUDGET)
                        runnable |= q.eligible
            changed = self.cleanup(backend_id)
            if runnable:
                try:
                    changed.update(self._backends[backend_id].step())
                finally:
                    changed.update(self.cleanup(backend_id))
            return changed

    def _execution_lock(self, backend_id: str) -> threading.RLock:
        try:
            return self._backend_locks[backend_id]
        except KeyError as exc:
            raise ValidationError(f"unknown backend: {backend_id}") from exc

    def cleanup(self, backend_id: str = "default") -> set[str]:
        """Archive terminal outputs before releasing engine state on the execution thread."""
        changed: set[str] = set()
        with self._execution_lock(backend_id):
            backend = self._backends[backend_id]
            for pool in self._backend_pools(backend_id):
                with pool.lock:
                    terminal_ids = tuple(pool.pending_cleanup)
                for qid in terminal_ids:
                    if qid in self._attached:
                        backend.cancel(qid)
                        self._results[qid] = backend.result(qid)
                        backend.release(qid)
                        self._attached.remove(qid)
                        changed.add(qid)
                    with pool.lock:
                        pool.pending_cleanup.discard(qid)
            drain = getattr(backend, "drain_releases", None)
            if drain is not None and changed:
                drain()
        return changed

    def result(self, query_id: str) -> GenerationResult:
        pool = self._query_pool(query_id)
        with self._backend_locks[pool.spec.backend_id]:
            if query_id in self._results:
                return self._results[query_id]
            return self._backends[pool.spec.backend_id].result(query_id)

    def release_pool(self, pool_id: str) -> None:
        pool = self._pool(pool_id)
        with self._execution_lock(pool.spec.backend_id):
            self.cleanup(pool.spec.backend_id)
            self._release(pool_id, pool)

    def _release(self, pool_id: str, pool: Pool) -> None:
        with self._lock, pool.lock:
            if self._pools.get(pool_id) is not pool:
                raise ValidationError("pool already released")
            if not pool.closed or any(
                q.lifecycle is not Lifecycle.TERMINAL for q in pool.queries.values()
            ):
                raise ValidationError("close and settle the pool before releasing it")
            for qid in pool.queries:
                self._queries.pop(qid)
                self._results.pop(qid, None)
            self._pools.pop(pool_id)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        for pool_id in tuple(self._pools):
            self.close_pool(pool_id)
        for backend_id, backend in self._backends.items():
            with self._backend_locks[backend_id]:
                self.cleanup(backend_id)
                backend.shutdown()

    def assert_invariants(self) -> None:
        for pool in tuple(self._pools.values()):
            pool.assert_invariants()

    def _pool(self, pool_id: str) -> Pool:
        try:
            return self._pools[pool_id]
        except KeyError as exc:
            raise ValidationError(f"unknown pool: {pool_id}") from exc

    def _query_pool(self, query_id: str) -> Pool:
        try:
            return self._pool(self._queries[query_id])
        except KeyError as exc:
            raise ValidationError(f"unknown query: {query_id}") from exc

    def _backend_pools(self, backend_id: str) -> tuple[Pool, ...]:
        with self._lock:
            return tuple(p for p in self._pools.values() if p.spec.backend_id == backend_id)
