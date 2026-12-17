from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from vbl import PoolSnapshot, Reason
from vbl_tasks import AnswerResolution, SampleKey

from .budget import BudgetPlan


@dataclass(frozen=True)
class StageResult:
    query_id: str
    input_ids: tuple[int, ...]
    token_ids: tuple[int, ...]
    text: str
    reason: Reason
    allocation: int | None
    hard_cap: int
    prefill_count: int
    recomputed_tokens: int
    preemptions: int
    request_identity: str
    first_grant: int = 0
    grant_count: int = 0
    granted: int = 0
    recycled: int = 0
    waits: int = 0

    @property
    def output_tokens(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True)
class StageRun:
    rows: Mapping[str, StageResult]
    snapshot: PoolSnapshot | None
    elapsed_seconds: float
    runner_seconds: float = 0.0
    method_id: str = ""
    diagnostics: Mapping[str, float] = field(default_factory=dict)

    @property
    def consumed(self) -> int:
        return self.snapshot.consumed if self.snapshot else 0


@dataclass(frozen=True, eq=False)
class ReasoningResult:
    plan: BudgetPlan
    stage: StageRun
    resolutions: Mapping[str, AnswerResolution]
    batch_id: str
    owner: object


@dataclass(frozen=True)
class Candidates:
    reasoning: ReasoningResult
    ids: tuple[str, ...]
    skipped: Mapping[str, str]


@dataclass(frozen=True)
class FinalizationResult:
    reasoning: ReasoningResult
    stage: StageRun
    resolutions: Mapping[str, AnswerResolution]
    allocations: Mapping[str, int]
    skipped: Mapping[str, str]


@dataclass(frozen=True)
class Prediction:
    key: SampleKey
    reasoning: StageResult
    reasoning_answer: AnswerResolution
    finalization: StageResult | None
    final_answer: AnswerResolution
    answer_source: str
    unanswered_reason: str | None

    @property
    def sample_id(self) -> str:
        return self.key.sample_id

    @property
    def complete(self) -> bool:
        return self.reasoning.reason not in FAILED and (
            self.finalization is None or self.finalization.reason not in FAILED
        )

    @property
    def natural_completion(self) -> bool:
        return self.reasoning.reason is Reason.EOS

    @property
    def forced(self) -> bool:
        return self.finalization is not None

    @property
    def total_output_tokens(self) -> int:
        return self.reasoning.output_tokens + (
            self.finalization.output_tokens if self.finalization else 0
        )


@dataclass(frozen=True)
class WorkflowResult:
    batch_id: str
    predictions: tuple[Prediction, ...]
    plan: BudgetPlan
    reasoning: StageRun
    answering: StageRun
    answer_allocations: Mapping[str, int]
    configuration: Mapping[str, Any]

    @property
    def total_output_tokens(self) -> int:
        return self.reasoning.consumed + self.answering.consumed

    @property
    def complete(self) -> bool:
        return all(
            row.reason not in FAILED
            for stage in (self.reasoning, self.answering)
            for row in stage.rows.values()
        )

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "complete": self.complete,
            "samples": len(self.predictions),
            "reasoning_budget": self.plan.reasoning_budget,
            "answer_budget": self.plan.answer_budget,
            "total_budget": self.plan.total_budget,
            "reasoning_tokens": self.reasoning.consumed,
            "answer_tokens": self.answering.consumed,
            "total_output_tokens": self.total_output_tokens,
            "unused_reasoning_budget": self.plan.reasoning_budget - self.reasoning.consumed,
            "unused_answer_budget": self.plan.answer_budget - self.answering.consumed,
            "answer_prefill_input_tokens": sum(
                len(r.input_ids) for r in self.answering.rows.values() if r.prefill_count
            ),
            "forced_answer_queries": len(self.answering.rows),
            "failed_queries": sum(
                r.reason in FAILED
                for s in (self.reasoning, self.answering)
                for r in s.rows.values()
            ),
            "reasoning_seconds": self.reasoning.elapsed_seconds,
            "answer_seconds": self.answering.elapsed_seconds,
            "reasoning_runner_seconds": self.reasoning.runner_seconds,
            "answer_runner_seconds": self.answering.runner_seconds,
            "policy_stats": dict(self.reasoning.diagnostics),
            "reasoning_pool": self.reasoning.snapshot.pool_id if self.reasoning.snapshot else None,
            "answer_pool": self.answering.snapshot.pool_id if self.answering.snapshot else None,
            "answer_allocations": dict(self.answer_allocations),
        }


FAILED = frozenset({Reason.ERROR, Reason.CANCELLED, Reason.POOL_CLOSED})
