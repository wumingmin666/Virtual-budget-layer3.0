"""Fixed, one-time allocations in query registration order."""

from __future__ import annotations

from collections.abc import Mapping

from vbl import Finish, Grant, Lifecycle, Reason
from vbl.control import PolicyContext, PolicyDecision
from vbl.errors import ValidationError
from vbl.types import Operation


class FixedPolicy:
    def __init__(self, allocations: Mapping[str, int] | None = None):
        if allocations is not None and not isinstance(allocations, Mapping):
            raise ValidationError("allocations must map unique query IDs to amounts")
        self._provided = None if allocations is None else dict(allocations)

    def allocate(self, caps: Mapping[str, int], total: int) -> dict[str, int]:
        if type(total) is not int or total < 0 or not caps:
            raise ValidationError("a nonempty batch and nonnegative integer budget are required")
        if self._provided is None:
            base, extra = divmod(total, len(caps))
            amounts = {qid: base + int(i < extra) for i, qid in enumerate(caps)}
        else:
            if self._provided.keys() != caps.keys():
                raise ValidationError("allocation IDs must exactly match the batch")
            amounts = dict(self._provided)
        for qid, cap in caps.items():
            amount = amounts[qid]
            if not isinstance(qid, str) or not qid or type(cap) is not int or cap < 1:
                raise ValidationError("invalid query ID or hard cap")
            if type(amount) is not int or not 0 <= amount <= cap:
                raise ValidationError(f"invalid allocation for {qid}")
        if sum(amounts.values()) > total:
            raise ValidationError("fixed allocations exceed pool budget")
        return amounts

    def decide(self, context: PolicyContext) -> PolicyDecision:
        s = context.snapshot
        # The ledger remembers committed credits even after a full reclaim or runner restart.
        amounts = self.allocate({k: q.hard_cap for k, q in s.queries.items()}, s.total_budget)
        return fixed_decision(context, amounts)


def fixed_decision(context: PolicyContext, amounts: Mapping[str, int]) -> PolicyDecision:
    """Use already validated quotas when a workflow fixes membership before admission."""
    s = context.snapshot
    ops: list[Operation] = []
    for qid, q in s.queries.items():
        if q.lifecycle is not Lifecycle.OPEN or q.remaining or q.in_flight:
            continue
        if not q.has_received_credit and amounts[qid]:
            ops.append(Grant(qid, amounts[qid]))
        else:
            ops.append(Finish(qid, Reason.BUDGET))
    return PolicyDecision(tuple(ops))
