"""Own one pool for the duration of a fixed batch, leaving the runtime reusable."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from uuid import uuid4

from vbl import GenerationResult, PoolSnapshot, PoolSpec, QuerySpec, VBLRuntime
from vbl.control import Runner, RunState
from vbl.errors import NoProgress, ValidationError

from .policy import FixedPolicy


@dataclass(frozen=True)
class BatchResult:
    queries: Mapping[str, GenerationResult]
    snapshot: PoolSnapshot
    allocations: Mapping[str, int]
    state: RunState


def run_fixed(
    runtime: VBLRuntime,
    requests: Mapping[str, object],
    *,
    total_budget: int,
    hard_cap: int,
    allocations: Mapping[str, int] | None = None,
    backend_id: str = "default",
) -> BatchResult:
    """Validate the whole batch before submission. The caller retains the engine."""
    if not isinstance(requests, Mapping):
        raise ValidationError("requests must map unique query IDs to backend requests")
    items = dict(requests)
    policy = FixedPolicy(allocations)
    amounts = policy.allocate(dict.fromkeys(items, hard_cap), total_budget)
    pool = uuid4().hex
    runtime.create_pool(PoolSpec(pool, total_budget, backend_id))
    try:
        for qid, request in items.items():
            spec = QuerySpec(qid, pool, hard_cap)
            if amounts[qid]:
                runtime.add_query(spec, request)
            else:
                runtime.skip_query(spec)
        with Runner(runtime, pool, policy) as runner:
            state = runner.run()
        if state is RunState.WAITING_FOR_CONTROL:
            raise NoProgress("fixed batch stopped before completion")
        return BatchResult(
            MappingProxyType({k: runtime.result(k) for k in items}),
            runtime.snapshot(pool),
            MappingProxyType(amounts),
            state,
        )
    finally:
        runtime.close_pool(pool)
        runtime.release_pool(pool)
