"""Selection and grants against a single ledger snapshot."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from vbl import Blocker, Grant, Lifecycle, PoolSnapshot
from vbl.control import PolicyContext, PolicyDecision


def positive(n: int, name: str) -> int:
    if type(n) is not int or n <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return n


def candidates(s: PoolSnapshot, capacity: int) -> tuple[list[str], int]:
    active = sum(bool(q.remaining or q.in_flight) for q in s.queries.values())
    return [
        k
        for k, q in s.queries.items()
        if q.lifecycle is Lifecycle.OPEN
        and not q.remaining
        and not q.in_flight
        and q.consumed < q.hard_cap
        and Blocker.POLICY_HOLD not in q.blockers
    ], max(0, capacity - active)


def grants(
    s: PoolSnapshot,
    ranked: Iterable[str],
    slots: int,
    quantum: int,
    limits: Mapping[str, int] | None = None,
) -> tuple[Grant, ...]:
    free = s.unallocated
    ops: list[Grant] = []
    for k in ranked:
        if not free or len(ops) >= slots:
            break
        q = s.queries[k]
        amount = min(
            quantum, free, q.hard_cap - q.consumed, limits[k] if limits is not None else quantum
        )
        if amount > 0:
            ops.append(Grant(k, amount))
            free -= amount
    return tuple(ops)


class ServiceOrder:
    """Observe applied grants only. Stable sort preserves registration order on ties."""

    def __init__(self) -> None:
        self.last: dict[str, int] = {}

    def observe(self, ctx: PolicyContext) -> None:
        for e in ctx.events:
            if e.kind == "plan_applied":
                for op in e.payload["operations"]:
                    if op["kind"] == "Grant":
                        self.last[op["query_id"]] = e.sequence

    def rank(self, ids: list[str]) -> list[str]:
        return sorted(ids, key=lambda k: self.last.get(k, -1))


def proposal(
    ctx: PolicyContext, ids: list[str], ops: tuple[Grant, ...], **info: object
) -> PolicyDecision:
    return PolicyDecision(
        ops,
        {"candidates": len(ids), "free": ctx.snapshot.unallocated, **info},
        {k: ctx.snapshot.queries[k].consumed for k in ids},
    )


def candidate_step(interval: int, step: int | None, cap: int | None = None) -> int:
    """Only evaluate endpoints supported by the predictor."""
    if step is None:
        step = interval
    if positive(step, "allocation_step") % positive(interval, "interval") or (
        cap is not None and step > cap
    ):
        raise ValueError("allocation_step outside trained grid")
    return step
