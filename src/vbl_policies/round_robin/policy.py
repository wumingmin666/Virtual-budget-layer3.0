from __future__ import annotations

from vbl.control import PolicyContext, PolicyDecision

from ..common.scheduling import ServiceOrder, candidates, grants, positive, proposal
from ..preparation import PolicyBatch, PreparedPolicy


class RoundRobinPolicy:
    needs_prompt = False

    def __init__(self, quantum: int = 16, capacity: int = 32):
        self.quantum = positive(quantum, "quantum")
        self.capacity = positive(capacity, "capacity")
        self.order = ServiceOrder()

    def prepare(self, batch: PolicyBatch) -> PreparedPolicy:
        return PreparedPolicy(RoundRobinPolicy(self.quantum, self.capacity), "round_robin")

    def decide(self, context: PolicyContext) -> PolicyDecision:
        self.order.observe(context)
        s = context.snapshot
        ids, slots = candidates(s, self.capacity)
        if not ids or not slots or not s.unallocated:
            return PolicyDecision()
        ranked = self.order.rank(ids)
        return proposal(
            context, ids, grants(s, ranked, slots, self.quantum), slots=slots, ranking=ranked
        )
