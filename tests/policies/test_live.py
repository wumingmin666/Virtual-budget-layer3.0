"""Signed gains, cross-window planning and workflow stopping behaviour."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from vbl import Grant, PoolSpec, QuerySpec, Reason, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import PolicyContext, Runner
from vbl.models import FeatureBatch, FeatureSpec
from vbl_policies import Member, PolicyBatch, RoundRobinPolicy
from vbl_policies.live_correct import LiveCorrectPolicy
from vbl_policies.live_gain import LiveGainPolicy
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter


def run(rt, factory, budget=12):
    model = ScriptedModelAdapter({"a": "!" * 20, "b": "?" * 20}, {"a": "5", "b": "2"})
    wf = ReasoningWorkflow(
        rt,
        model,
        NumericTask(),
        reasoning_policy_factory=factory,
        answer_budget=AnswerBudget.guaranteed(4),
        finalize_on_policy_finish=True,
    )
    return wf.run(
        [TaskInput(k, {"question": k}) for k in "ab"],
        reasoning_budget=budget,
        reasoning_hard_cap=12,
    )


def fake_model(rows):
    return SimpleNamespace(cap=12, interval=4, predict=lambda values: rows)


def test_distinct_objectives(initial_backend):
    gain = fake_model([[0.3, 0.65, 0.65, 0.65], [0.85, 0.88, 0.9, 0.92]])
    with VBLRuntime(initial_backend("ab")) as rt:
        a = run(rt, LiveGainPolicy(gain, 4), 4)
    with VBLRuntime(initial_backend("ab")) as rt:
        b = run(rt, LiveCorrectPolicy(fake_model([[0.45] * 3, [0.8] * 3]), 4), 4)
    assert [s.reasoning.output_tokens for s in a.predictions] == [4, 0]
    assert [s.reasoning.output_tokens for s in b.predictions] == [0, 4]


def test_negative_gain_and_below_grid_finalize_once(initial_backend):
    with VBLRuntime(initial_backend("ab")) as rt:
        factory = LiveGainPolicy(fake_model([[0.8, 0.7, 0.6, 0.8]] * 2), 4)
        for budget in (2, 12):
            r = run(rt, factory, budget)
            assert r.reasoning.consumed == 0
            assert all(p.reasoning.reason == Reason.POLICY and p.forced for p in r.predictions)
            assert r.answering.consumed == 2


@pytest.mark.parametrize("bad", [[0.2], [0.2, 0.4, 0.3, 1.1], [0.2, 0.3, float("nan"), 0.1]])
def test_broken_prediction_cleans_up(initial_backend, bad):
    with VBLRuntime(initial_backend("ab")) as rt:
        with pytest.raises(ValueError, match="probability"):
            run(rt, LiveGainPolicy(fake_model([bad] * 2), 4))
        assert not rt._pools and not rt._queries
        assert run(rt, RoundRobinPolicy(4)).complete


def test_barrier_and_gap():
    batch = PolicyBatch((Member("a", "a", 12, (10,)),), 12, 256)
    policy = LiveGainPolicy(fake_model([]), 4).prepare(batch).policy
    with VBLRuntime(FakeBackend()) as rt:
        rt.create_pool(PoolSpec("p", 12))
        rt.add_query(QuerySpec("a", "p", 12), FakeRequest(20))
        rt.apply("p", Grant("a", 1))
        ctx = PolicyContext(rt.snapshot("p"), (), {}, {})
        assert not policy.decide(ctx).operations and not policy.observations(ctx)
        rt.step()
        with pytest.raises(ValueError, match="misaligned"):
            policy.decide(replace(ctx, snapshot=rt.snapshot("p")))


def test_negative_first_window_then_replan():
    class Observed(FakeBackend):
        def observe(self, rows):
            keys = [(r.query_id, r.expected_consumed) for r in rows]
            return FeatureBatch(rows, tuple(2 + a for _, a in keys), keys)

    table = {
        ("a", 0): [0.40, 0.35, 0.72],
        ("b", 0): [0.70, 0.80, 0.84],
        ("a", 16): [0.79, 0.83, 1.0],
    }
    model = SimpleNamespace(cap=32, interval=16, predict=lambda keys: [table[k] for k in keys])
    factory = LiveGainPolicy(model)
    assert (factory.capacity, factory.quantum) == (8, 16)
    batch = PolicyBatch(tuple(Member(k, k, 32, (1, 2, 3)) for k in "ab"), 32, 256)
    backend = Observed()
    backend.capabilities = replace(
        backend.capabilities, sample_recovery=True, model_features=(FeatureSpec(2),)
    )
    with VBLRuntime(backend) as rt:
        rt.create_pool(PoolSpec("p", 32))
        for k in "ab":
            rt.add_query(QuerySpec(k, "p", 32), FakeRequest(64))
        with Runner(rt, "p", factory.prepare(batch).policy) as runner:
            runner.run()
            rt.assert_invariants()
            d1, d2 = [r["diagnostics"] for r in runner.history]
    assert d1["components"]["a"]["probabilities"][0] == 0.4
    assert d1["curves"]["a"] == pytest.approx([-0.05, 0.32])
    assert d1["planned"] == {"a": 32, "b": 0} and d1["grants"] == {"a": 16}
    assert d2["updated"] == ("a",) and d2["grants"] == {"b": 16}


@pytest.mark.parametrize("method", [LiveCorrectPolicy, LiveGainPolicy])
def test_default_capacity_limits_grants_not_observations(method):
    class Backend(FakeBackend):
        def observe(self, rows):
            return FeatureBatch(rows, (1,) * len(rows), [(int(r.query_id), 0) for r in rows])

    class Model:
        cap = 32
        interval = 16

        def predict(self, values):
            return [
                ([0.0] if method is LiveGainPolicy else []) + [0.1 + 0.01 * i] * 2
                for i, _ in values
            ]

    backend = Backend()
    backend.capabilities = replace(
        backend.capabilities, sample_recovery=True, model_features=(FeatureSpec(2),)
    )
    members = tuple(Member(str(i), str(i), 32, (1, 2)) for i in range(12))
    plan = method(Model()).prepare(PolicyBatch(members, 192, 1024))
    assert not plan.track_prefixes and plan.allocations is None
    with VBLRuntime(backend) as rt:
        rt.create_pool(PoolSpec("p", 192))
        for m in members:
            rt.add_query(QuerySpec(m.query_id, "p", 32), FakeRequest(16))
        with Runner(rt, "p", plan.policy) as runner:
            runner.run()
            a, b = [d["diagnostics"] for d in runner.history]
        assert a["prediction_rows"] == 12 and len(a["grants"]) == 8
        assert list(a["selected"]) == list(map(str, range(11, 3, -1)))
        assert b["prediction_rows"] == 0 and len(b["grants"]) == 4
        assert rt.snapshot("p").consumed == 192
        rt.assert_invariants()
