import pytest

from vbl import PlanResult, PlanStatus, Reason, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl_policies import (
    FixedPolicy,
    RoundRobinPolicy,
    build_factory,
    run_fixed,
)
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter


def test_fixed_only():
    assert isinstance(build_factory("fixed").policy, FixedPolicy)
    for name in ("static", "StaticPolicy", "efficiency", "max_finish"):
        with pytest.raises(ValueError, match="unknown method"):
            build_factory(name)
    with VBLRuntime(FakeBackend()) as rt:
        result = run_fixed(
            rt, {"A": FakeRequest(1), "B": FakeRequest(10)}, total_budget=5, hard_cap=6
        )
        assert result.allocations == {"A": 3, "B": 2}
        assert result.snapshot.consumed == 3


def test_recycle_tail_and_batch_isolation():
    with VBLRuntime(FakeBackend()) as rt:
        rr = RoundRobinPolicy(16, 2)
        flow = ReasoningWorkflow(
            rt,
            ScriptedModelAdapter({"A": "?" * 50, "B": "?" * 300}, {"A": "5", "B": "6"}),
            NumericTask(),
            reasoning_policy_factory=rr,
            answer_budget=AnswerBudget.guaranteed(16),
        )
        inputs = [TaskInput(s, {"question": s}) for s in "AB"]
        for _ in range(2):
            result = flow.run(inputs, reasoning_budget=256, reasoning_hard_cap=256)
            a, b = result.reasoning.rows.values()
            assert (a.output_tokens, b.output_tokens) == (50, 206)
            assert a.recycled == 14 and a.grant_count == 4
            assert b.granted == 206 and b.grant_count == 13 and b.first_grant == 16
            assert b.reason == Reason.POOL_BUDGET
            assert a.prefill_count == b.prefill_count == 1
            assert not b.preemptions and not b.recomputed_tokens
            assert result.answering.consumed == 2 and result.complete
            assert result.configuration["method_id"] == "round_robin"
        assert not rr.order.last and not rt._pools


def test_conflict_does_not_advance_service_order_or_count_grants(monkeypatch):
    with VBLRuntime(FakeBackend()) as rt:
        apply = rt.apply_plan
        attempts = []

        def conflict_once(plan):
            attempts.append(plan.operations)
            if len(attempts) == 1:
                return PlanResult(plan.plan_id, PlanStatus.CONFLICT, 0, 0)
            return apply(plan)

        monkeypatch.setattr(rt, "apply_plan", conflict_once)
        wf = ReasoningWorkflow(
            rt,
            ScriptedModelAdapter(dict.fromkeys("AB", "?" * 20)),
            NumericTask(),
            reasoning_policy_factory=RoundRobinPolicy(4, 1),
        )
        r = wf.run(
            [TaskInput(k, {"question": k}) for k in "AB"],
            reasoning_budget=7,
            reasoning_hard_cap=20,
        )
        assert attempts[0] == attempts[1]
        assert r.reasoning.diagnostics["conflicts"] == 1
        assert [(p.reasoning.grant_count, p.reasoning.granted) for p in r.predictions] == [
            (1, 4),
            (1, 3),
        ]
        assert r.reasoning.consumed == 7


def test_late_grant_and_waiting():
    with VBLRuntime(FakeBackend()) as rt:
        flow = ReasoningWorkflow(
            rt,
            ScriptedModelAdapter(dict.fromkeys("ABC", "?" * 20)),
            NumericTask(),
            reasoning_policy_factory=RoundRobinPolicy(4, 2),
        )
        r = flow.run(
            [TaskInput(s, {"question": s}) for s in "ABC"],
            reasoning_budget=12,
            reasoning_hard_cap=20,
        )
        assert [p.reasoning.output_tokens for p in r.predictions] == [4, 4, 4]
        assert all(p.reasoning.granted == 4 for p in r.predictions)
        with pytest.raises(ValueError):
            ReasoningWorkflow(
                rt,
                flow.executor.model.adapter,
                NumericTask(),
                reasoning_policy=FixedPolicy(),
                reasoning_policy_factory=RoundRobinPolicy(),
            )
        assert not rt._pools


@pytest.mark.parametrize("args", [(0, 1), (True, 1), (1, -2)])
def test_positive(args):
    with pytest.raises(ValueError):
        RoundRobinPolicy(*args)
