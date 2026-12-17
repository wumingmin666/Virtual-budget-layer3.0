import json

import pytest

from vbl import (
    Exhaustion,
    Grant,
    Hold,
    Lifecycle,
    PlanStatus,
    PoolSpec,
    QuerySpec,
    Reason,
    Resume,
    VBLRuntime,
)
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import PolicyDecision, Runner, RunState
from vbl.errors import EventGap, PlanRejected, ValidationError
from vbl.observation import JsonlRecorder


def prepare(rt):
    rt.create_pool(PoolSpec("p", 10))
    rt.add_query(QuerySpec("q", "p", 10), FakeRequest(length=3))


def test_incremental_prefix_alignment_and_recorder(tmp_path):
    path = tmp_path / "record.jsonl"

    class Policy:
        def decide(self, c):
            q = c.snapshot.queries["q"]
            assert len(c.prefixes.get("q", ())) == q.consumed
            assert all(e.sequence <= c.snapshot.event_sequence for e in c.events)
            assert c.query_data["q"] == ("input",)
            if q.lifecycle is Lifecycle.OPEN and not q.remaining:
                return PolicyDecision((Grant("q", 1),), expected_consumed={"q": q.consumed})
            return PolicyDecision()

    with VBLRuntime(FakeBackend()) as rt:
        prepare(rt)
        with (
            JsonlRecorder(rt, "p", path) as rec,
            Runner(
                rt, "p", Policy(), recorder=rec, track_prefixes=True, query_data={"q": ["input"]}
            ) as run,
        ):
            assert run.run() is RunState.COMPLETE
            assert len(run.history) == 3
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len([r for r in rows if r["type"] == "decision"]) == 3
        assert [r["sequence"] for r in rows if r["type"] == "event"] == list(
            range(1, rt.snapshot("p").event_sequence + 1)
        )


def test_rejected_plan_does_not_spin():
    class TooMuch:
        def decide(self, c):
            return PolicyDecision((Grant("q", 11),))

    with VBLRuntime(FakeBackend()) as rt:
        prepare(rt)
        with Runner(rt, "p", TooMuch()) as runner, pytest.raises(PlanRejected):
            runner.run()
        assert len(runner.history) == 1


def test_wait_is_not_exhaustion_and_gap_is_explicit():
    class Nothing:
        def decide(self, c):
            assert not c.prefixes
            return PolicyDecision()

    backend = FakeBackend()
    with VBLRuntime(backend) as rt:
        prepare(rt)
        with Runner(rt, "p", Nothing()) as runner:
            assert runner.run() is RunState.WAITING_FOR_CONTROL
            assert backend.step_calls == 0
            rt.apply("p", Grant("q", 2))
            assert runner.run() is RunState.WAITING_FOR_CONTROL
            assert backend.step_calls == 2
        with Runner(rt, "p", Nothing(), max_pending_events=1) as runner, pytest.raises(EventGap):
            runner.step()


def test_conflict_gets_fresh_context():
    class Late:
        first = True

        def decide(self, c):
            if self.first:
                self.first = False
                rt.apply("p", Hold("q"))
                return PolicyDecision((Grant("q", 3),))
            if c.last_result and c.last_result.status is PlanStatus.CONFLICT:
                return PolicyDecision((Resume("q"), Grant("q", 3)))
            return PolicyDecision()

    with VBLRuntime(FakeBackend()) as rt:
        prepare(rt)
        with Runner(rt, "p", Late()) as runner:
            assert runner.run() is RunState.COMPLETE
            assert [r["result"].status for r in runner.history] == [
                PlanStatus.CONFLICT,
                PlanStatus.APPLIED,
            ]
            assert rt.snapshot("p").consumed == 3


def test_finish_mode_and_multiple_pools():
    with VBLRuntime(FakeBackend()) as rt:
        prepare(rt)
        rt.create_pool(PoolSpec("other", 4))
        rt.add_query(QuerySpec("q2", "other", 4, Exhaustion.FINISH), FakeRequest())
        rt.apply("other", Grant("q2", 1))
        rt.apply("p", Grant("q", 3))
        rt.step()
        rt.step()
        assert rt.result("q2").reason == Reason.BUDGET
        assert rt.snapshot("other").consumed == 1
        assert rt.snapshot("p").consumed == 2
        with pytest.raises(ValidationError):
            rt.release_pool("p")
    assert rt.result("q").reason == Reason.POOL_CLOSED
    with pytest.raises(ValidationError):
        rt.step()
