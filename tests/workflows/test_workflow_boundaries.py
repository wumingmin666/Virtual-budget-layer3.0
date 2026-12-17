"""Control, data isolation and resource boundaries at the task/runtime seam."""

import json
from dataclasses import replace

import pytest

from vbl import Reason, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl_datasets import JsonlAdapter
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter

ITEM = TaskInput("item", {"question": "What is 1 + 1?"})


@pytest.mark.parametrize("reason", [Reason.CANCELLED, Reason.POOL_CLOSED])
def test_aborted_requests_never_retried(reason):
    class AbortBackend(FakeBackend):
        def step(self):
            for qid, state in self._states.items():
                state.gate.finish(qid, reason)
            return set()

    with VBLRuntime(AbortBackend()) as runtime:
        flow = ReasoningWorkflow(
            runtime,
            ScriptedModelAdapter({"item": "2"}),
            NumericTask(),
            answer_budget=AnswerBudget.guaranteed(),
        )
        result = flow.run([ITEM], reasoning_budget=2, reasoning_hard_cap=4)
        assert not result.complete and result.answering.snapshot is None
        assert result.predictions[0].unanswered_reason == reason.value


def test_stage_identity_and_batch_validation():
    with VBLRuntime(FakeBackend()) as runtime:
        flow = ReasoningWorkflow(runtime, ScriptedModelAdapter({"item": "2"}), NumericTask())
        for rows in ([], [ITEM, ITEM], [ITEM, replace(ITEM, split="train")]):
            with pytest.raises(ValueError):
                flow.run(rows, total_budget=1, reasoning_hard_cap=1)
        plan = flow.plan_budget([ITEM], total_budget=1, reasoning_hard_cap=1)
        first = flow.run_reasoning([ITEM], plan)
        other = flow.run_reasoning([ITEM], plan)
        with pytest.raises(ValueError):
            flow.run_reasoning([replace(ITEM, inputs={"question": "wrong"})], plan)
        with pytest.raises(ValueError):
            flow.combine(other, flow.run_finalization(flow.select_candidates(first), plan))


def test_labels_do_not_affect_prompts_or_candidate_selection(tmp_path):
    path = tmp_path / "queries.jsonl"
    snapshots = []
    with VBLRuntime(FakeBackend()) as runtime:
        adapter = ScriptedModelAdapter({"x": "partial"}, {"x": "2"})
        flow = ReasoningWorkflow(
            runtime, adapter, NumericTask(), answer_budget=AnswerBudget.guaranteed(4)
        )
        for reference in (None, 2, "different label"):
            path.write_text(json.dumps({"id": "x", "problem": "1+1", "solution": reference}))
            result = flow.run(
                next(JsonlAdapter(path).iter_batches(1)).inputs,
                reasoning_budget=4,
                reasoning_hard_cap=4,
            )
            p = result.predictions[0]
            snapshots.append(
                (
                    p.reasoning.input_ids,
                    p.finalization.input_ids,
                    result.answer_allocations,
                    p.final_answer,
                    p.total_output_tokens,
                )
            )
        assert snapshots[0] == snapshots[1] == snapshots[2]


def test_finalization_failure_is_not_a_format_error():
    with VBLRuntime(FakeBackend()) as runtime:
        flow = ReasoningWorkflow(
            runtime,
            ScriptedModelAdapter({"item": "none"}, {"item": FakeRequest(fail_at=1)}),
            NumericTask(),
            answer_budget=AnswerBudget.guaranteed(4),
        )
        result = flow.run([ITEM], reasoning_budget=4, reasoning_hard_cap=4)
        assert not result.complete
        assert result.summary["failed_queries"] == 1 and result.answering.consumed == 1
        assert result.predictions[0].unanswered_reason == "backend_error"
        assert not runtime._pools


def test_zero_tokens_do_not_trigger_fake_prefill():
    with VBLRuntime(FakeBackend()) as runtime:
        flow = ReasoningWorkflow(runtime, ScriptedModelAdapter({}), NumericTask())
        result = flow.run([ITEM], total_budget=0, reasoning_hard_cap=4)
        assert result.complete and result.total_output_tokens == 0
        assert result.predictions[0].reasoning.prefill_count == 0
        assert result.predictions[0].unanswered_reason == "disabled"
