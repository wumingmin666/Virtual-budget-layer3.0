"""Read-only policy inputs and the commands a policy may propose."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..models.features import FeatureBatch, FeatureRequest
from ..types import Event, Operation, PlanResult, PoolSnapshot, freeze


@dataclass(frozen=True)
class PolicyContext:
    snapshot: PoolSnapshot
    events: tuple[Event, ...]
    prefixes: Mapping[str, tuple[int, ...]]
    query_data: Mapping[str, Any]
    last_result: PlanResult | None = None
    features: FeatureBatch | None = None


@dataclass(frozen=True)
class PolicyDecision:
    operations: tuple[Operation, ...] = ()
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    expected_consumed: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "operations", tuple(self.operations))
        object.__setattr__(self, "diagnostics", freeze(self.diagnostics))
        object.__setattr__(self, "expected_consumed", freeze(self.expected_consumed))


class Policy(Protocol):
    def decide(self, context: PolicyContext) -> PolicyDecision: ...


class ObservingPolicy(Policy, Protocol):
    """Optional, pure declaration evaluated before deciding on a stable snapshot."""

    def observations(self, context: PolicyContext) -> tuple[FeatureRequest, ...]: ...
