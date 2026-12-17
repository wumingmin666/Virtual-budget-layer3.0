"""Batch-scoped adaptation. Policies never receive labels or backend objects."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Protocol

from vbl import CommandPlan, Lifecycle, PlanResult
from vbl.control import Policy, PolicyContext, PolicyDecision
from vbl.errors import ValidationError
from vbl.models import FeatureRequest

from .fixed.policy import FixedPolicy, fixed_decision


@dataclass(frozen=True)
class Member:
    sample_id: str
    query_id: str
    hard_cap: int
    prompt_ids: tuple[int, ...] = ()
    dataset_id: str = ""
    split: str = ""


@dataclass(frozen=True)
class PolicyBatch:
    members: tuple[Member, ...]
    budget: int
    context_limit: int

    @property
    def caps(self) -> dict[str, int]:
        return {m.query_id: m.hard_cap for m in self.members}


@dataclass(frozen=True)
class PreparedPolicy:
    policy: Policy
    method_id: str
    allocations: Mapping[str, int] | None = None
    track_prefixes: bool = False
    prediction_seconds: float = 0
    solve_seconds: float = 0
    prediction_calls: int = 0

    def __post_init__(self) -> None:
        if self.allocations is not None:
            if isinstance(self.policy, DeferredFixed):
                raise ValidationError("deferred allocation cannot include precomputed quotas")
            object.__setattr__(self, "allocations", MappingProxyType(dict(self.allocations)))

    def committed_allocations(self) -> Mapping[str, int] | None:
        if isinstance(self.policy, DeferredFixed):
            return self.policy.allocations
        return self.allocations


@dataclass(frozen=True)
class AllocationProposal:
    """Per-attempt diagnostics accompany the quotas until the plan is accepted."""

    amounts: Mapping[str, int]
    diagnostics: Mapping[str, object]


class DeferredFixed:
    """One fresh instance per registered batch. A conflict discards the proposal."""

    def __init__(self, allocate: Callable[[PolicyContext], Mapping[str, int] | AllocationProposal]):
        self.allocate = allocate
        self.allocations: Mapping[str, int] | None = None
        self._proposal: Mapping[str, int] | None = None

    def observations(self, context: PolicyContext) -> tuple[FeatureRequest, ...]:
        if self.allocations is not None:
            return ()
        if any(
            q.lifecycle is not Lifecycle.OPEN or q.has_received_credit or q.in_flight
            for q in context.snapshot.queries.values()
        ):
            raise ValidationError("deferred allocation requires a fresh batch")
        return tuple(FeatureRequest(k, 0) for k in context.snapshot.queries)

    def decide(self, context: PolicyContext) -> PolicyDecision:
        if self.allocations is not None:
            return fixed_decision(context, self.allocations)
        if context.features is None:
            raise ValidationError("missing initial features")
        s = context.snapshot
        caps = {k: q.hard_cap for k, q in s.queries.items()}
        proposal = self.allocate(context)
        diagnostics: Mapping[str, object] = {}
        if isinstance(proposal, AllocationProposal):
            diagnostics = proposal.diagnostics
            proposal = proposal.amounts
        if not isinstance(proposal, Mapping):
            raise ValidationError("deferred allocation must return a complete mapping")
        valid = FixedPolicy(proposal).allocate(caps, s.unallocated)
        self._proposal = MappingProxyType(valid)
        return replace(fixed_decision(context, valid), diagnostics=diagnostics)

    def on_applied(self, plan: CommandPlan, result: PlanResult) -> None:
        if self.allocations is None:
            self.allocations = self._proposal
            self._proposal = None


class PolicyFactory(Protocol):
    @property
    def needs_prompt(self) -> bool: ...
    def prepare(self, batch: PolicyBatch) -> PreparedPolicy: ...


@dataclass(frozen=True)
class BoundQuotas:
    amounts: Mapping[str, int]

    def decide(self, context: PolicyContext) -> PolicyDecision:
        return fixed_decision(context, self.amounts)


def fixed_plan(
    batch: PolicyBatch, allocations: Mapping[str, int], method_id: str = "fixed"
) -> PreparedPolicy:
    return PreparedPolicy(BoundQuotas(MappingProxyType(dict(allocations))), method_id, allocations)


@dataclass(frozen=True)
class DirectFactory:
    policy: Policy
    needs_prompt: bool = False

    def prepare(self, batch: PolicyBatch) -> PreparedPolicy:
        if isinstance(self.policy, DeferredFixed):
            return PreparedPolicy(DeferredFixed(self.policy.allocate), "deferred_fixed")
        if isinstance(self.policy, FixedPolicy):
            quotas = self.policy.allocate(
                {m.sample_id: m.hard_cap for m in batch.members}, batch.budget
            )
            return fixed_plan(batch, {m.query_id: quotas[m.sample_id] for m in batch.members})
        return PreparedPolicy(self.policy, type(self.policy).__name__)


def validate(batch: PolicyBatch, prepared: PreparedPolicy) -> None:
    values = prepared.allocations
    if values is None:
        return
    caps = batch.caps
    if (
        values.keys() != caps.keys()
        or any(type(n) is not int or not 0 <= n <= caps[qid] for qid, n in values.items())
        or sum(values.values()) > batch.budget
    ):
        raise ValidationError("invalid fixed allocation for batch")
