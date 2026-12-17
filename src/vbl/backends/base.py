from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from vbl.models.features import FeatureSpec
from vbl.types import Blocked, Closed, Observation, Permit, QuerySnapshot, Reason, Settlement


@dataclass(frozen=True)
class BackendCapabilities:
    step_level_control: bool = True
    budget_wait_resume: bool = True
    hold_resume: bool = True
    kv_retention: str = "resident"
    token_ids_observable: bool = True
    text_delta_observable: bool = False
    max_in_flight_tokens: int = 1
    sampling: tuple[str, ...] = ("greedy",)
    structured_outputs: tuple[str, ...] = ()
    resident_capacity: int = 32
    model_features: tuple[FeatureSpec, ...] = ()


@dataclass(frozen=True)
class FeatureUsage:
    observation_prefill_tokens: int = 0
    observation_boundary_tokens: int = 0
    observation_hits: int = 0
    recovered_samples: int = 0
    unused_observations: int = 0


@dataclass(frozen=True)
class GenerationResult:
    query_id: str
    token_ids: tuple[int, ...]
    reason: Reason | None
    prefill_count: int
    recomputed_tokens: int = 0
    preemptions: int = 0
    request_identity: str = ""
    feature_usage: FeatureUsage = FeatureUsage()


class Gate(Protocol):
    def query_snapshot(self, query_id: str) -> QuerySnapshot: ...
    def is_eligible(self, query_id: str) -> bool: ...
    def reserve(self, query_id: str, requested: int = 1) -> Permit | Blocked | Closed: ...
    def settle(
        self,
        permit_id: str,
        accepted_tokens: int,
        observation: Observation | None = None,
        terminal_reason: Reason | None = None,
    ) -> Settlement: ...
    def refund(self, permit_id: str, reason: str) -> Settlement: ...
    def finish(self, query_id: str, reason: Reason) -> None: ...


class BackendAdapter(Protocol):
    capabilities: BackendCapabilities

    def submit(self, query_id: str, request: object, gate: Gate) -> None: ...
    def step(self) -> set[str]: ...
    def cancel(self, query_id: str) -> None: ...
    def result(self, query_id: str) -> GenerationResult: ...
    def release(self, query_id: str) -> None: ...
    def shutdown(self) -> None: ...
