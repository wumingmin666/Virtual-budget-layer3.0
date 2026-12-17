from dataclasses import replace

import pytest

from vbl import Grant, Hold, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.errors import CapabilityError, ConflictError, ValidationError
from vbl.models import FeatureBatch, FeatureRequest, FeatureSpec


class ObservedFake(FakeBackend):
    def __init__(self):
        super().__init__()
        self.capabilities = replace(self.capabilities, model_features=(FeatureSpec(2),))
        self.reads = []
        self.cache = {}

    def observe(self, rows):
        self.reads.append(rows)
        hits = sum(self.cache.get(r.query_id) == r.expected_consumed for r in rows)
        self.cache.update({r.query_id: r.expected_consumed for r in rows})
        positions = tuple(len(self._states[r.query_id].output) for r in rows)
        assert positions == tuple(r.expected_consumed for r in rows)
        return FeatureBatch(
            rows,
            positions,
            [[r.query_id, p] for r, p in zip(rows, positions, strict=True)],
            hits=hits,
        )

    def release(self, query_id):
        self.cache.pop(query_id, None)
        super().release(query_id)


def test_boundaries():
    b = ObservedFake()
    with VBLRuntime(b) as rt:
        for key in "pq":
            rt.create_pool(PoolSpec(key, 8))
            rt.add_query(QuerySpec(key, key, 8), FakeRequest(12))
        rt.step()
        assert b.step_calls == 0
        before = rt.snapshot("p")
        row = FeatureRequest("p", 0)
        with rt.observe("p", [row]) as batch:
            assert batch.values == [["p", 0]]
        assert before == rt.snapshot("p")
        with pytest.raises(ValidationError):
            _ = batch.values
        for bad in ([], [row, row], [FeatureRequest("q", 0)], [FeatureRequest("p", 1)]):
            with pytest.raises(ValidationError):
                rt.observe("p", bad)
        with pytest.raises(CapabilityError):
            rt.observe("p", [FeatureRequest("p", 0, "unknown")])
        rt.apply("p", Grant("p", 1))
        with pytest.raises(ConflictError):
            rt.observe("p", [row], expected_snapshot=before)
        permit = rt.gate.reserve("p")
        with pytest.raises(ValidationError):
            rt.observe("p", [row])
        rt.gate.refund(permit.permit_id, "test")
        rt.apply("p", Hold("p"))
        with pytest.raises(ValidationError):
            rt.observe("p", [row])
        rt.cancel_query("p")
        with pytest.raises(ValidationError):
            rt.observe("p", [row])
        assert b.reads == [(row,)]
    with VBLRuntime(FakeBackend()) as rt:
        rt.create_pool(PoolSpec("p", 8))
        with pytest.raises(CapabilityError):
            rt.observe("p", [row])


def test_observation_conflicts_and_committed_allocation(monkeypatch):
    from vbl import Resume
    from vbl.control import Runner
    from vbl_policies import DeferredFixed

    backend = ObservedFake()
    with VBLRuntime(backend) as rt:
        rt.create_pool(PoolSpec("p", 4))
        for q in "ab":
            rt.add_query(QuerySpec(q, "p", 4), FakeRequest(6))
        calls = []
        original = backend.observe

        def conflict(rows):
            result = original(rows)
            if len(backend.reads) == 1:
                rt.apply("p", Hold("b"), Resume("b"))
            return result

        monkeypatch.setattr(backend, "observe", conflict)

        def allocate(ctx):
            calls.append(ctx)
            assert not policy.allocations
            assert sum(e.kind == "query_added" for e in ctx.events) == 2
            if len(calls) == 1:
                rt.apply("p", Hold("b"), Resume("b"))
                return {"a": 0, "b": 4}
            return {"a": 3, "b": 0}

        policy = DeferredFixed(allocate)
        events = []
        with Runner(rt, "p", policy, observe=events.extend) as runner:
            runner.run()
            assert runner.feature_stats["observation_calls"] == 3
            assert runner.feature_stats["observation_conflicts"] == 1
            h = runner.history
            assert h[0]["plan_id"] != h[1]["plan_id"]
            assert h[0]["expected_consumed"] == {"a": 0, "b": 0}
            assert len({e.sequence for e in events}) == len(events)
        assert policy.allocations == {"a": 3, "b": 0}
        assert len(rt.result("a").token_ids) == 3 and not rt.result("b").token_ids
        for ctx in calls:
            with pytest.raises(ValidationError):
                _ = ctx.features.values
        rt.assert_invariants()


def test_stale_snapshot_reused_names():
    with VBLRuntime(ObservedFake()) as r:
        for i in range(2):
            r.create_pool(PoolSpec("p", 4))
            r.add_query(QuerySpec("q", "p", 4), FakeRequest())
            if i == 0:
                first = r.snapshot("p")
            else:
                with pytest.raises(ConflictError):
                    r.observe("p", [FeatureRequest("q", 0)], expected_snapshot=first)
            r.close_pool("p")
            r.release_pool("p")


def test_empty_plan_hold_and_expiry():
    from vbl.control import PolicyDecision, Runner, RunState

    class Watch:
        def observations(self, ctx):
            q = ctx.snapshot.queries["q"]
            return () if q.status == "held" else (FeatureRequest("q", q.consumed),)

        def decide(self, ctx):
            if ctx.features is None:
                return PolicyDecision()
            self.view = ctx.features
            return PolicyDecision(diagnostics={"prediction_calls": 1})

    b = ObservedFake()
    with VBLRuntime(b) as r:
        r.create_pool(PoolSpec("p", 4))
        r.add_query(QuerySpec("q", "p", 4), FakeRequest())
        policy = Watch()
        stats = []
        with Runner(r, "p", policy, on_diagnostics=stats.append) as runner:
            assert runner.run() is RunState.WAITING_FOR_CONTROL
            assert not runner.history
            assert stats[0]["prediction_calls"] == 1
            assert runner.feature_stats["observation_rows"] == 1
            with pytest.raises(ValidationError):
                _ = policy.view.values
            r.apply("p", Hold("q"))
            assert runner.run() is RunState.WAITING_FOR_CONTROL
            assert len(b.reads) == 1


@pytest.mark.parametrize("mode", ["basic", "decisions", "detail"])
def test_synchronous_rounds_and_supplement(tmp_path, mode):
    from vbl import Finish, Reason
    from vbl.control import PolicyDecision
    from vbl_tasks import NumericTask, TaskInput
    from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter

    class Script:
        def observations(self, ctx):
            s = ctx.snapshot
            if s.in_flight or any(q.remaining for q in s.queries.values()):
                return ()
            if s.consumed == 0:
                return tuple(FeatureRequest(k, 0) for k in s.queries)
            if s.consumed == 26:
                return (FeatureRequest(list(s.queries)[1], 16),)
            return ()

        def decide(self, ctx):
            s = ctx.snapshot
            a, b, c = s.queries
            if s.in_flight or any(q.remaining for q in s.queries.values()):
                assert ctx.features is None
                return PolicyDecision()
            if s.consumed == 0:
                assert ctx.features.positions == (0, 0, 0)
                return PolicyDecision((Grant(a, 16), Grant(b, 16)))
            if s.consumed == 26:
                assert s.unallocated == 38 and ctx.features.values == [[b, 16]]
                return PolicyDecision((Grant(c, 16),))
            assert s.consumed == 42
            return PolicyDecision((Finish(b, Reason.BUDGET), Finish(c, Reason.BUDGET)))

    backend = ObservedFake()
    with VBLRuntime(backend) as rt:
        wf = ReasoningWorkflow(
            rt,
            ScriptedModelAdapter(
                {"a": "xx  #### 1", "b": "b" * 50, "c": "c" * 50}, {"b": "2", "c": "3"}
            ),
            NumericTask.hash_numeric(),
            reasoning_policy=Script(),
            event_dir=tmp_path if mode != "basic" else None,
            decisions_only=mode == "decisions",
            answer_budget=AnswerBudget.guaranteed(4),
        )
        inputs = tuple(TaskInput(k, {"question": "q"}) for k in "abc")
        result = wf.run(inputs, reasoning_budget=64, reasoning_hard_cap=48)
        stage = result.reasoning
        assert stage.rows["a"].recycled == 6
        assert [row.output_tokens for row in stage.rows.values()] == [10, 16, 16]
        assert all(row.allocation is None for row in stage.rows.values())
        assert (
            result.answering.consumed == 2
            and result.answering.diagnostics["observation_calls"] == 0
        )
        assert stage.diagnostics["observation_rows"] == 4 and len(backend.reads) == 2
        assert not backend._states and not rt._pools
        assert all("FeatureBatch" not in f.read_text() for f in tmp_path.rglob("*.jsonl"))


def test_deferred_archive_and_reuse():
    from vbl_policies import DeferredFixed
    from vbl_tasks import NumericTask, TaskInput
    from vbl_workflows import ReasoningWorkflow, ScriptedModelAdapter

    backend = ObservedFake()
    with VBLRuntime(backend) as rt:

        def allocate(ctx):
            assert len(ctx.features.rows) == 2
            a, b = ctx.snapshot.queries
            return {a: 4, b: 0}

        wf = ReasoningWorkflow(
            rt,
            ScriptedModelAdapter({"a": "xx", "b": "bb"}),
            NumericTask.hash_numeric(),
            reasoning_policy=DeferredFixed(allocate),
        )
        inputs = tuple(TaskInput(k, {"question": "q"}) for k in "ab")
        for _ in range(2):
            rows = wf.run(inputs, reasoning_budget=4, reasoning_hard_cap=4).reasoning.rows
            assert [r.allocation for r in rows.values()] == [4, 0]
            assert rows["a"].first_grant == rows["a"].granted == 4 and rows["a"].recycled == 2
            assert rows["b"].grant_count == 0
        assert wf.run(inputs, reasoning_budget=0, reasoning_hard_cap=4).reasoning.consumed == 0
        assert len(backend.reads) == 2


def test_cached_dependency_and_empty_conflict():
    from vbl import PlanStatus
    from vbl.control import PolicyDecision, Runner

    backend = ObservedFake()
    with VBLRuntime(backend) as r:
        r.create_pool(PoolSpec("p", 8))
        for q in "ab":
            r.add_query(QuerySpec(q, "p", 4), FakeRequest())
        r.apply("p", Grant("b", 2))

        class Watch:
            def observations(self, ctx):
                return (FeatureRequest("a", 0),)

            def decide(self, ctx):
                if not ctx.snapshot.consumed:
                    # A concurrent settlement can move an unobserved candidate
                    # without changing the control version.
                    r.step()
                    assert r.snapshot("p").control_version == ctx.snapshot.control_version
                    return PolicyDecision((Grant("a", 1),))
                assert ctx.features.hits == 1
                return PolicyDecision()

        with Runner(r, "p", Watch()) as runner:
            runner.step()
            record = runner.history[0]
            assert record["result"].status is PlanStatus.CONFLICT
            assert record["expected_consumed"] == {"a": 0, "b": 0}
            runner.step()
            assert not r.snapshot("p").queries["a"].has_received_credit
            assert r.snapshot("p").consumed == 2


@pytest.mark.parametrize("leak", [False, True])
def test_decision_failure_releases_view(leak):
    from vbl.control import PolicyDecision, Runner

    class Broken:
        def observations(self, ctx):
            return (FeatureRequest("q", 0),)

        def decide(self, ctx):
            self.batch = ctx.features
            if leak:
                return PolicyDecision((Grant("q", 1),), {"feature": self.batch})
            raise RuntimeError("prediction failed")

    with VBLRuntime(ObservedFake()) as r:
        r.create_pool(PoolSpec("p", 2))
        r.add_query(QuerySpec("q", "p", 2), FakeRequest())
        policy = Broken()
        with Runner(r, "p", policy) as runner:
            with pytest.raises(ValidationError if leak else RuntimeError):
                runner.run()
            assert not runner.history and not r.snapshot("p").consumed
            with pytest.raises(ValidationError):
                _ = policy.batch.values
