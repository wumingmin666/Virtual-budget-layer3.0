from dataclasses import replace

import pytest

from vbl import Finish, Grant, Reason, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import PolicyDecision
from vbl.errors import CapacityError, NoProgress, ValidationError
from vbl_policies import FixedPolicy, run_fixed
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter


def inputs(ids="a"):
    return tuple(TaskInput(i, {"question": "q"}) for i in ids)


@pytest.fixture
def rt():
    backend = FakeBackend()
    with VBLRuntime(backend) as runtime:
        yield runtime
        runtime.assert_invariants()
        assert not runtime._pools and not backend._states


def test_accounting_and_staged(rt):
    model = ScriptedModelAdapter(
        {"a": "#### 1", "b": "?" * 20, "c": "invalid", "d": "!" * 11},
        {"b": "22", "c": "3", "d": "?"},
    )
    wf = ReasoningWorkflow(
        rt, model, NumericTask.hash_numeric(), answer_budget=AnswerBudget.best_effort(5, 4)
    )
    batch = inputs("adcb")
    plan = wf.plan_budget(batch, total_budget=45, reasoning_hard_cap=16)
    reasoning = wf.run_reasoning(batch, plan)
    candidates = wf.select_candidates(reasoning)
    with pytest.raises(ValueError):
        wf.run_finalization(replace(candidates, ids=("a",)), plan)
    answers = wf.run_finalization(candidates, plan)
    with pytest.raises(ValueError):
        wf.run_finalization(candidates, plan)
    result = wf.combine(reasoning, answers)
    assert result.answer_allocations == {"b": 2, "c": 2, "d": 1}
    assert result.reasoning.consumed == 33 and result.answering.consumed == 4
    assert (
        result.total_output_tokens == 37
        and result.plan.total_budget - result.total_output_tokens == 8
    )
    assert result.summary["reasoning_pool"] != result.summary["answer_pool"]
    assert [p.answer_source for p in result.predictions] == [
        "natural",
        "unanswered",
        "forced",
        "forced",
    ]
    assert result.predictions[1].unanswered_reason == "invalid_format"
    again = wf.run(batch, total_budget=45, reasoning_hard_cap=16)
    for p, other in zip(result.predictions, again.predictions, strict=True):
        assert (p.final_answer, p.total_output_tokens) == (
            other.final_answer,
            other.total_output_tokens,
        )
        if p.finalization:
            assert p.finalization.hard_cap == result.answer_allocations[p.sample_id]
            suffix = tuple(map(ord, wf.task.finalization.instruction))
            assert (
                p.finalization.input_ids == p.reasoning.input_ids + p.reasoning.token_ids + suffix
            )


def test_no_answer_needed_even_at_cap(rt):
    wf = ReasoningWorkflow(
        rt,
        ScriptedModelAdapter({"a": r"\boxed{7}xx", "b": r"\boxed{0}"}),
        NumericTask(),
        answer_budget=AnswerBudget.guaranteed(4),
    )
    result = wf.run(inputs("ab"), reasoning_budget=18, reasoning_hard_cap=9)
    assert result.answering.snapshot is None and result.summary["unused_answer_budget"] == 8
    assert [p.reasoning.reason for p in result.predictions] == [Reason.HARD_CAP, Reason.EOS]
    assert all(p.answer_source == "natural" for p in result.predictions)


def test_only_reasoning_matches_fixed(rt):
    model = ScriptedModelAdapter({"a": "xyz", "b": "123456"})
    alloc = {"a": 5, "b": 2}
    res = ReasoningWorkflow(rt, model, NumericTask(), reasoning_policy=FixedPolicy(alloc)).run(
        inputs("ab"), total_budget=8, reasoning_hard_cap=8
    )
    base = run_fixed(
        rt,
        {s: model.request("reasoning", s) for s in alloc},
        total_budget=8,
        hard_cap=8,
        allocations=alloc,
    )
    assert res.total_output_tokens == base.snapshot.consumed
    for p in res.predictions:
        raw = base.queries[p.sample_id]
        assert (p.reasoning.token_ids, p.reasoning.reason) == (raw.token_ids, raw.reason)
        assert p.unanswered_reason == "disabled"
    with pytest.raises(ValidationError):
        ReasoningWorkflow(rt, model, NumericTask(), reasoning_policy=FixedPolicy(alloc)).run(
            inputs(), total_budget=8, reasoning_hard_cap=8
        )


def test_zero_budgets(rt):
    wf = ReasoningWorkflow(
        rt,
        ScriptedModelAdapter({}, {"a": "1"}),
        NumericTask(),
        answer_budget=AnswerBudget.best_effort(1, 4),
    )
    result = wf.run(inputs("ba"), total_budget=1, reasoning_hard_cap=4)
    assert result.reasoning.consumed == 0 and result.total_output_tokens == 1
    assert all(not p.reasoning.prefill_count for p in result.predictions)
    assert result.predictions[0].unanswered_reason == "no_credit"
    assert result.predictions[1].final_answer.canonical == "1"


def test_thinking_state(rt):
    from vbl_workflows import OutputProtocol

    scripts = {"a": r"\boxed{5}", "b": r"\boxed{6}</think>answer \boxed{7}"}
    model = ScriptedModelAdapter(scripts, {"a": "1"}, assistant_prefix="<think>\n")
    wf = ReasoningWorkflow(
        rt,
        model,
        NumericTask(),
        answer_budget=AnswerBudget.guaranteed(4),
        output_protocol=OutputProtocol(),
    )
    a, b = wf.run(inputs("ab"), reasoning_budget=80, reasoning_hard_cap=40).predictions
    assert a.reasoning_answer.status == "thinking" and a.final_answer.canonical == "1"
    assert "</think>" in model.decode(a.finalization.input_ids)
    assert b.final_answer.canonical == "7" and not b.finalization


def test_capacity(rt):
    task = NumericTask()
    size = len(task.build_prompt(inputs()[0]).content) + 2 + len(task.finalization.instruction) + 4

    def run(limit, spec):
        model = ScriptedModelAdapter({"a": "??"}, {"a": "1"}, max_model_len=limit)
        return ReasoningWorkflow(rt, model, task, output_protocol=None, answer_budget=spec).run(
            inputs(), reasoning_budget=2, reasoning_hard_cap=2
        )

    assert run(size, AnswerBudget.guaranteed(4)).answering.consumed == 1
    with pytest.raises(CapacityError):
        run(size - 1, AnswerBudget.guaranteed(4))
    assert (
        run(size - 1, AnswerBudget.best_effort(4, 4)).predictions[0].unanswered_reason
        == "context_limit"
    )


class StopPolicy:
    def decide(self, ctx):
        qid = next(iter(ctx.snapshot.queries))
        assert ctx.query_data[qid]["sample_id"] == "a"
        if not ctx.snapshot.consumed:
            return PolicyDecision((Grant(qid, 1),))
        if ctx.snapshot.queries[qid].terminal_reason is None:
            assert len(ctx.prefixes[qid]) == 1 and ctx.events
            return PolicyDecision((Finish(qid),))
        return PolicyDecision()


@pytest.mark.parametrize("allow", [True, False])
def test_policy_finish(rt, allow):
    model = ScriptedModelAdapter({"a": "abc"}, {"a": "5"})
    result = ReasoningWorkflow(
        rt,
        model,
        NumericTask(),
        reasoning_policy=StopPolicy(),
        track_prefixes=True,
        answer_budget=AnswerBudget.guaranteed(1),
        finalize_on_policy_finish=allow,
    ).run(inputs(), reasoning_budget=4, reasoning_hard_cap=4)
    assert result.answering.consumed == int(allow)
    assert result.predictions[0].reasoning.reason == Reason.POLICY


def test_failure_cleanup_and_reuse():
    class Wait:
        def decide(self, ctx):
            return PolicyDecision()

    model = ScriptedModelAdapter({"a": "a", "b": FakeRequest(fail_at=0)})
    backend = FakeBackend(capacity=1)
    with VBLRuntime(backend) as rt:

        def run(ids, policy=None):
            return ReasoningWorkflow(
                rt,
                model,
                NumericTask(),
                reasoning_policy=policy,
                answer_budget=AnswerBudget.guaranteed(2),
            ).run(inputs(ids), reasoning_budget=4, reasoning_hard_cap=4)

        with pytest.raises(CapacityError):
            run("ab")
        with pytest.raises(NoProgress):
            run("a", Wait())
        result = run("b")
        assert not result.complete and result.answering.snapshot is None
        assert result.predictions[0].unanswered_reason == "backend_error"
        assert not backend._states and not rt._pools
        assert (
            ReasoningWorkflow(rt, model, NumericTask())
            .run(inputs(), total_budget=1, reasoning_hard_cap=1)
            .complete
        )
