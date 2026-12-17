"""Eligibility and exact-prefix final requests. No gold answers are available here."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from vbl import Reason, StructuredOutputConstraint
from vbl.errors import CapabilityError, CapacityError
from vbl_policies import FixedPolicy, PreparedPolicy
from vbl_tasks import AnswerResolution, Task

from .budget import AnswerBudget
from .execution import StageExecutor, Submission, query_ids
from .model_io import Sampling
from .results import FAILED, Candidates, FinalizationResult, ReasoningResult


@dataclass(frozen=True)
class Finalizer:
    executor: StageExecutor
    task: Task
    spec: AnswerBudget
    sampling: Sampling
    mode: str
    finalize_on_policy_finish: bool

    def __post_init__(self) -> None:
        if self.mode not in ("constrained", "prompt_only"):
            raise ValueError("invalid finalization mode")

    def constraint(self) -> StructuredOutputConstraint | None:
        if self.mode == "prompt_only" or self.spec.mode == "none":
            return None
        rule = self.task.contract.constraint
        if not rule or rule[0] not in self.executor.model.supported:
            raise CapabilityError("backend lacks required answer constraint")
        return StructuredOutputConstraint(*rule)

    def preflight(self) -> int:
        self.constraint()
        if self.spec.mode != "guaranteed":
            return 0
        instruction = self.task.finalization.instruction
        return self.spec.max_tokens + max(
            len(self.executor.model.suffix(instruction, t)) for t in (True, False)
        )

    def select(self, reasoning: ReasoningResult) -> Candidates:
        ids = []
        skipped = {}
        for sid, row in reasoning.stage.rows.items():
            if row.reason in FAILED:
                skipped[sid] = row.reason.value
            elif reasoning.resolutions[sid].valid:
                continue
            elif row.reason is Reason.POLICY and not self.finalize_on_policy_finish:
                skipped[sid] = "policy_finished"
            elif self.spec.mode == "none":
                skipped[sid] = "disabled"
            else:
                ids.append(sid)
        return Candidates(reasoning, tuple(ids), MappingProxyType(skipped))

    def run(self, candidates: Candidates) -> FinalizationResult:
        first = candidates.reasoning
        allocations = first.plan.allocations(candidates.ids)
        skipped = dict(candidates.skipped)
        requests = {}
        io = self.executor.model
        constraint = self.constraint()
        for sid, amount in allocations.items():
            if not amount:
                skipped[sid] = "no_credit"
                continue
            row = first.stage.rows[sid]
            thinking = first.resolutions[sid].status == "thinking"
            suffix = io.suffix(self.task.finalization.instruction, thinking)
            ids = row.input_ids + row.token_ids + suffix
            if len(ids) + amount > io.limit and self.spec.mode == "best_effort":
                skipped[sid] = "context_limit"
                continue
            if len(ids) + amount > io.limit:
                raise CapacityError("guaranteed answer exceeds preflight bound")
            req = io.build("answer", sid, ids, amount, self.sampling, constraint)
            requests[sid] = Submission(ids, req, amount)
        qids = query_ids(first.batch_id, "answer", tuple(requests))
        quotas = {qids[s]: r.cap for s, r in requests.items()}
        stage = self.executor.execute(
            first.batch_id,
            "answer",
            requests,
            first.plan.answer_budget,
            PreparedPolicy(FixedPolicy(quotas), "fixed", quotas),
        )
        resolutions = {}
        for sid, row in stage.rows.items():
            if row.reason in FAILED:
                resolution = AnswerResolution(False, row.reason.value, row.text)
            else:
                resolution = self.task.contract.resolve_final(row.text)
            resolutions[sid] = resolution
            if not resolution.valid:
                skipped[sid] = resolution.status
        return FinalizationResult(
            first,
            stage,
            MappingProxyType(resolutions),
            MappingProxyType(allocations),
            MappingProxyType(skipped),
        )
