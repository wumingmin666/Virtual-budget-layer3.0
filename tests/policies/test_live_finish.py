"""Controlled curves exercise actual VBL planning, admission and EOS accounting."""

from dataclasses import replace

import pytest

from vbl import PlanResult, PlanStatus, PoolSpec, QuerySpec, Reason, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import Runner
from vbl.models import FeatureBatch, FeatureSpec
from vbl_policies import Member, PolicyBatch
from vbl_policies.live_correct import LiveCorrectPolicy
from vbl_policies.live_finish import LiveFinishPolicy
from vbl_policies.live_gain import LiveGainPolicy


class Observed(FakeBackend):
    def __init__(self):
        super().__init__()
        self.capabilities = replace(
            self.capabilities, sample_recovery=True, model_features=(FeatureSpec(2),)
        )
        self.reads = []

    def observe(self, rows):
        values = [(r.query_id, len(self._states[r.query_id].output)) for r in rows]
        self.reads.append(values)
        assert [a for _, a in values] == [r.expected_consumed for r in rows]
        return FeatureBatch(rows, tuple(2 + a for _, a in values), values)


class Controlled:
    interval = 16
    cap = 64

    def predict(self, values):
        return [[0.9 if a == 0 and k == "a" else 0.8 if k == "b" else 0.7] * 4 for k, a in values]


def replay(
    cache=True,
    budget=64,
    model=None,
    conflict=False,
    quantum=16,
    method=LiveFinishPolicy,
    allocation_step=None,
):
    backend = Observed()
    if method is LiveGainPolicy and model is None:
        model = Controlled()
        model.predict = lambda values: [[0, *row] for row in Controlled().predict(values)]
    factory = method(
        model or Controlled(), quantum, 1, cache_predictions=cache, allocation_step=allocation_step
    )
    members = tuple(Member(k, k, 64, (1, 2, 3)) for k in "ab")
    prepared = factory.prepare(PolicyBatch(members, budget, 256))
    assert not prepared.track_prefixes
    with VBLRuntime(backend) as rt:
        rt.create_pool(PoolSpec("pool", budget))
        for k, n in (("a", 80), ("b", 10)):
            rt.add_query(QuerySpec(k, "pool", 64), FakeRequest(n))
        if conflict:
            apply = rt.apply_plan

            def reject_once(plan):
                rt.apply_plan = apply
                return PlanResult(plan.plan_id, PlanStatus.CONFLICT, 0, 0)

            rt.apply_plan = reject_once
        with Runner(rt, "pool", prepared.policy) as runner:
            runner.run()
            rt.assert_invariants()
            return (backend.reads, [r["diagnostics"] for r in runner.history], rt.snapshot("pool"))


@pytest.mark.parametrize("method", [LiveFinishPolicy, LiveCorrectPolicy, LiveGainPolicy])
def test_pause_resume_recycle_and_cache_equivalence(method):
    reads, rounds, s = replay(method=method)
    assert reads == [[("a", 0), ("b", 0)], [("a", 16)], [("a", 32)]]
    assert [d["grants"] for d in rounds] == [{"a": 16}, {"b": 16}, {"a": 16}, {"a": 16}, {}]
    assert [d["free"] for d in rounds] == [64, 48, 38, 22, 6]
    assert rounds[0]["planned"] == {"a": 16, "b": 16}
    assert rounds[1]["positions"] == {"a": 18, "b": 2}
    assert rounds[2]["prediction_calls"] == 0 and rounds[2]["limits"] == {"a": 38}
    assert rounds[2]["curves"]["a"] == (0.7,) * 4
    assert rounds[-1]["stop"] == "below_grid"
    assert s.consumed == 58 and s.unallocated == 6
    assert s.queries["b"].terminal_reason is Reason.EOS
    more, uncached, other = replay(False, method=method)
    assert sum(map(len, more)) == 6
    for field in ["positions", "curves", "planned", "grants", "free"]:
        assert [d[field] for d in rounds] == [d[field] for d in uncached]
    assert s.queries == other.queries


@pytest.mark.parametrize("method", [LiveFinishPolicy, LiveCorrectPolicy, LiveGainPolicy])
def test_conflict_replans_without_reobserving(method):
    reads, rounds, s = replay(conflict=True, method=method)
    assert reads == replay(method=method)[0] and rounds[1]["updated"] == ()
    assert s.consumed == 58 and rounds[1]["grants"] == rounds[0]["grants"]


def test_no_value_and_initial_tail():
    model = Controlled()
    model.predict = lambda values: [[0.0] * 4 for _ in values]
    reads, rounds, s = replay(budget=15)
    assert not reads and rounds[0]["stop"] == "below_grid" and s.consumed == 0
    _, rounds, s = replay(model=model)
    assert rounds[0]["stop"] == "no_positive_gain" and s.unallocated == 64


def test_only_grant_quantum_from_long_plan():
    model = Controlled()
    model.predict = lambda values: [[0.0, 0.0, 0.0, 1.0] for _ in values]
    _, rounds, s = replay(model=model, quantum=32)
    assert rounds[0]["planned"] == {"a": 64, "b": 0}
    assert rounds[0]["grants"] == {"a": 32}
    assert rounds[1]["stop"] == "no_positive_gain" and s.consumed == 32


@pytest.mark.parametrize("bad", [[0.1], [0.5, 0.4, 0.9, 1.0], [0.1, 0.2, 0.3, float("nan")]])
def test_malformed_cdf_rejected(bad):
    model = Controlled()
    model.predict = lambda values: [bad for _ in values]
    with pytest.raises(ValueError, match="CDF"):
        replay(model=model)


def test_grid_and_position(monkeypatch):
    with pytest.raises(ValueError, match="quantum"):
        LiveFinishPolicy(Controlled(), 17)
    observe = Observed.observe

    def off_by_one(self, rows):
        f = observe(self, rows)
        f.positions = tuple(n - 1 for n in f.positions)
        return f

    monkeypatch.setattr(Observed, "observe", off_by_one)
    with pytest.raises(ValueError, match="misaligned"):
        replay()


@pytest.mark.parametrize("method", [LiveFinishPolicy, LiveCorrectPolicy, LiveGainPolicy])
def test_coarse_plan_short_grant(method):
    _, rounds, snapshot = replay(method=method, allocation_step=32, quantum=16)
    assert rounds[0]["planned"] == {"a": 32, "b": 32}
    assert rounds[0]["grants"] == {"a": 16}
    assert all(n % 32 == 0 for row in rounds for n in row["planned"].values())
    assert snapshot.consumed + snapshot.unallocated == 64
