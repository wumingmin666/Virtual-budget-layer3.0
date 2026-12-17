"""Conditional completion per token with a single initial forecast."""

from __future__ import annotations

from collections.abc import Mapping
from time import perf_counter

from vbl.control import PolicyContext, PolicyDecision

from ..common.numeric import check_vector
from ..common.optimization import completion_curve
from ..common.scheduling import ServiceOrder, candidates, grants, positive, proposal
from .priority import index


class GreedyFinishPolicy:
    def __init__(
        self,
        distributions: Mapping[str, tuple[float, ...]],
        *,
        interval: int = 16,
        quantum: int = 16,
        capacity: int = 32,
    ):
        self.values = dict(distributions)
        self.interval = positive(interval, "interval")
        self.quantum = positive(quantum, "quantum")
        self.capacity = positive(capacity, "capacity")
        self.order = ServiceOrder()
        for v in self.values.values():
            check_vector(v, len(v), cdf=True)

    def decide(self, context: PolicyContext) -> PolicyDecision:
        self.order.observe(context)
        s = context.snapshot
        ids, slots = candidates(s, self.capacity)
        if not ids or not slots or not s.unallocated:
            return PolicyDecision()
        start = perf_counter()
        scores = {}
        for k in ids:
            item = s.queries[k]
            limit = min(item.hard_cap - item.consumed, s.unallocated)
            curve = completion_curve(self.values[k], self.interval, item.consumed, limit)
            scores[k] = index(curve, limit, self.quantum)
        fallback = not any(v[0] > 0 for v in scores.values())
        ranked = (
            self.order.rank(ids)
            if fallback
            else sorted(ids, key=lambda k: (-scores[k][0], scores[k][1], s.queries[k].consumed))
        )
        return proposal(
            context,
            ids,
            grants(s, ranked, slots, self.quantum),
            slots=slots,
            scores=scores,
            ranking=ranked,
            fallback=fallback,
            solve_seconds=perf_counter() - start,
        )
