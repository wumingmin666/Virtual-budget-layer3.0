"""Synchronous, two-stage generation. The application owns labels and the Runtime."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4
from weakref import WeakSet

from vbl import Reason, VBLRuntime
from vbl.control import Policy
from vbl.errors import CapacityError
from vbl.models import ModelAdapter
from vbl_policies import DirectFactory, FixedPolicy, Member, PolicyBatch, PolicyFactory
from vbl_policies.preparation import validate
from vbl_tasks import AnswerResolution, Task, TaskInput

from .budget import AnswerBudget, BudgetPlan, BudgetPlanner
from .execution import StageExecutor, Submission, query_ids
from .finalizer import Finalizer
from .model_io import ModelIO, OutputProtocol, Sampling, ScriptedModelAdapter
from .results import (
    FAILED,
    Candidates,
    FinalizationResult,
    Prediction,
    ReasoningResult,
    WorkflowResult,
)

_NO_ANSWER = AnswerBudget.none()
_GREEDY = Sampling()


class ReasoningWorkflow:
    def __init__(
        self,
        runtime: VBLRuntime,
        model_adapter: ModelAdapter | ScriptedModelAdapter,
        task: Task,
        *,
        reasoning_policy: Policy | None = None,
        reasoning_policy_factory: PolicyFactory | None = None,
        answer_budget: AnswerBudget = _NO_ANSWER,
        finalization_mode: str = "prompt_only",
        reasoning_sampling: Sampling = _GREEDY,
        answer_sampling: Sampling = _GREEDY,
        output_protocol: OutputProtocol | None = None,
        finalize_on_policy_finish: bool = False,
        backend_id: str = "default",
        event_dir: Path | None = None,
        track_prefixes: bool = False,
        decisions_only: bool = False,
    ):
        self.planner = BudgetPlanner(answer_budget)
        if reasoning_policy is not None and reasoning_policy_factory is not None:
            raise ValueError("provide a policy or a policy factory, not both")
        self.policy = FixedPolicy() if reasoning_policy is None else reasoning_policy
        self.factory: PolicyFactory = (
            reasoning_policy_factory
            if reasoning_policy_factory is not None
            else DirectFactory(self.policy)
        )
        self.task = task
        self.sampling = reasoning_sampling
        caps = runtime.backend_capabilities(backend_id)
        io = ModelIO(model_adapter, caps.structured_outputs, output_protocol)
        self.executor = StageExecutor(
            runtime, io, backend_id, event_dir, track_prefixes, decisions_only
        )
        self.finalizer = Finalizer(
            self.executor,
            task,
            answer_budget,
            answer_sampling,
            finalization_mode,
            finalize_on_policy_finish,
        )
        self._owner = object()
        self._finalized: WeakSet[ReasoningResult] = WeakSet()

    def plan_budget(
        self,
        inputs: Iterable[TaskInput],
        *,
        reasoning_hard_cap: int,
        total_budget: int | None = None,
        reasoning_budget: int | None = None,
    ) -> BudgetPlan:
        return self.planner.plan(
            inputs,
            reasoning_hard_cap=reasoning_hard_cap,
            total_budget=total_budget,
            reasoning_budget=reasoning_budget,
        )

    def run_reasoning(
        self,
        inputs: Iterable[TaskInput],
        plan: BudgetPlan,
        *,
        seeds: Mapping[str, int] | None = None,
    ) -> ReasoningResult:
        if seeds is not None and set(seeds) != set(plan.ids):
            raise ValueError("request seeds do not match batch")
        if tuple(inputs) != plan.inputs or plan.spec != self.planner.spec:
            raise ValueError("budget plan does not match this batch")
        extra = self.finalizer.preflight()
        io = self.executor.model
        cap = plan.reasoning_hard_cap
        batch_id = uuid4().hex
        qids = query_ids(batch_id, "reasoning", plan.ids)
        members = []
        prompts = {}
        requests = {}
        opened = {}
        for item in plan.inputs:
            sid = item.sample_id
            ids, opened[sid] = io.render(self.task.build_prompt(item))
            if len(ids) + cap + extra > io.limit:
                raise CapacityError(f"insufficient context for {sid} including reserved answer")
            prompts[sid] = ids
            members.append(
                Member(
                    sid,
                    qids[sid],
                    cap,
                    ids if self.factory.needs_prompt else (),
                    item.key.dataset_id,
                    item.key.split,
                )
            )
        batch = PolicyBatch(tuple(members), plan.reasoning_budget, io.limit)
        prepared = self.factory.prepare(batch)
        validate(batch, prepared)
        amounts = prepared.allocations
        for sid, ids in prompts.items():
            req = io.build(
                "reasoning",
                sid,
                ids,
                cap,
                self.sampling if seeds is None else replace(self.sampling, seed=seeds[sid]),
                skip=amounts is not None and not amounts[qids[sid]],
            )
            requests[sid] = Submission(ids, req, cap)
        stage = self.executor.execute(
            batch_id,
            "reasoning",
            requests,
            plan.reasoning_budget,
            prepared,
            requirement=getattr(self.factory, "feature_requirement", None),
        )
        answers = {}
        for sid, row in stage.rows.items():
            if row.reason in FAILED:
                answer = AnswerResolution(False, row.reason.value, row.text)
            else:
                answer = io.resolve(self.task, row.text, opened[sid], eos=row.reason is Reason.EOS)
            answers[sid] = answer
        return ReasoningResult(plan, stage, MappingProxyType(answers), batch_id, self._owner)

    def select_candidates(self, reasoning: ReasoningResult) -> Candidates:
        if reasoning.owner is not self._owner:
            raise ValueError("foreign reasoning result")
        return self.finalizer.select(reasoning)

    def run_finalization(self, candidates: Candidates, plan: BudgetPlan) -> FinalizationResult:
        first = candidates.reasoning
        if first.plan is not plan or candidates != self.select_candidates(first):
            raise ValueError("mismatched candidates or plan")
        if first in self._finalized:
            raise ValueError("this batch already entered finalization")
        self._finalized.add(first)
        return self.finalizer.run(candidates)

    def combine(self, reasoning: ReasoningResult, answers: FinalizationResult) -> WorkflowResult:
        if reasoning.owner is not self._owner or reasoning is not answers.reasoning:
            raise ValueError("mismatched workflow stages")
        rows = []
        for item in reasoning.plan.inputs:
            sid = item.sample_id
            natural = reasoning.resolutions[sid]
            final = answers.resolutions.get(sid, natural)
            source = "natural" if natural.valid else ("forced" if final.valid else "unanswered")
            rows.append(
                Prediction(
                    item.key,
                    reasoning.stage.rows[sid],
                    natural,
                    answers.stage.rows.get(sid),
                    final,
                    source,
                    answers.skipped.get(sid),
                )
            )
        io = self.executor.model
        config = MappingProxyType(
            {
                "model": io.adapter.model,
                "backend_id": self.executor.backend_id,
                "context_limit": io.limit,
                "output_protocol": io.protocol,
                "chat_template_kwargs": (
                    dict(io.adapter.chat_template_kwargs)
                    if isinstance(io.adapter, ModelAdapter)
                    and getattr(io.adapter, "chat_template_kwargs", None)
                    else None
                ),
                "task": type(self.task).__name__,
                "contract": self.task.contract.name,
                "instruction": self.task.finalization.instruction,
                "constraint": self.finalizer.constraint(),
                "reasoning_policy": type(self.policy).__name__
                if isinstance(self.factory, DirectFactory)
                else reasoning.stage.method_id,
                "method_id": reasoning.stage.method_id,
                "reasoning_sampling": self.sampling,
                "answer_sampling": self.finalizer.sampling,
                "answer_budget": self.planner.spec,
                "finalization_mode": self.finalizer.mode,
                "finalize_on_policy_finish": self.finalizer.finalize_on_policy_finish,
                "zero_reasoning_can_finalize": True,
                "reasoning_hard_cap": reasoning.plan.reasoning_hard_cap,
            }
        )
        return WorkflowResult(
            reasoning.batch_id,
            tuple(rows),
            reasoning.plan,
            reasoning.stage,
            answers.stage,
            answers.allocations,
            config,
        )

    def run(
        self,
        inputs: Iterable[TaskInput],
        *,
        reasoning_hard_cap: int,
        total_budget: int | None = None,
        reasoning_budget: int | None = None,
    ) -> WorkflowResult:
        plan = self.plan_budget(
            inputs,
            reasoning_hard_cap=reasoning_hard_cap,
            total_budget=total_budget,
            reasoning_budget=reasoning_budget,
        )
        reasoning = self.run_reasoning(plan.inputs, plan)
        answers = self.run_finalization(self.select_candidates(reasoning), plan)
        return self.combine(reasoning, answers)
