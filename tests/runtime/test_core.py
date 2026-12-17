from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vbl import (
    Blocked,
    Blocker,
    CommandPlan,
    Grant,
    Hold,
    Lifecycle,
    Observation,
    Permit,
    PlanStatus,
    PoolSpec,
    QuerySpec,
    Reason,
    Reclaim,
    Resume,
    Transfer,
    VBLRuntime,
)
from vbl.backends import FakeBackend, FakeRequest
from vbl.errors import ConflictError, EventGap, ValidationError


def setup(total=30, cap=30, event_capacity=16384):
    runtime = VBLRuntime()
    backend = FakeBackend()
    runtime.register_backend("fake", backend)
    runtime.create_pool(PoolSpec("p", total, "fake", event_capacity))
    for qid in ("a", "b"):
        runtime.add_query(QuerySpec(qid, "p", cap), FakeRequest(length=cap))
    return runtime, backend


def plan(runtime, *ops, plan_id=None, expected=None):
    snapshot = runtime.snapshot("p")
    return runtime.apply_plan(
        CommandPlan(
            plan_id or uuid4().hex,
            "p",
            snapshot.control_version,
            tuple(ops),
            expected or {},
        )
    )


def test_wait_resume_hold_and_resource_release():
    r, backend = setup()
    assert r.step("fake") == set()
    assert backend.step_calls == 0
    assert plan(r, Grant("a", 2)).status is PlanStatus.APPLIED
    r.step("fake")
    r.step("fake")
    original = r.result("a")
    assert r.snapshot("p").queries["a"].status == "waiting_budget"
    plan(r, Hold("a"), Grant("a", 2))
    r.step("fake")
    assert r.result("a").token_ids == original.token_ids
    plan(r, Resume("a"))
    r.step("fake")
    assert r.result("a").prefill_count == 1
    assert r.result("a").request_identity == original.request_identity
    r.cancel_query("a")
    r.cleanup("fake")
    assert r.result("a").reason is Reason.CANCELLED
    assert plan(r, Grant("a", 1)).status is PlanStatus.REJECTED
    r.assert_invariants()
    r.close_pool("p")
    r.cleanup("fake")
    r.release_pool("p")
    assert not backend._states


def test_lightweight_counts_are_immutable_accepted_only_and_event_aligned(monkeypatch):
    r, backend = setup()
    plan(r, Grant("a", 3))
    initial = r.token_counts("p")
    sub = r.subscribe("p", after=initial.event_sequence)
    permit = r.gate.reserve("a")
    assert isinstance(permit, Permit)
    assert r.token_counts("p").counts == {"a": 0, "b": 0}
    r.gate.refund(permit.permit_id, "not run")
    assert r.token_counts("p").counts["a"] == 0
    r.step("fake")
    boundary = r.token_counts("p")
    assert boundary.counts == {"a": 1, "b": 0}
    r.step("fake")
    events = sub.drain(until=boundary.event_sequence)
    assert sum(e.payload["token_count"] for e in events if e.kind == "tokens_committed") == 1
    assert boundary.counts["a"] == 1  # not a live mutable view
    with pytest.raises(TypeError):
        boundary.counts["a"] = 100
    assert initial.counts["a"] == 0

    # Counting never materializes backend results or ledger QuerySnapshots.
    def unexpected(*args, **kwargs):
        raise AssertionError("lightweight counters called the full-result path")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "result", unexpected)
        patch.setattr(r.gate, "query_snapshot", unexpected)
        assert r.token_counts("p").counts["a"] == 2
    permit = r.gate.reserve("a")
    assert isinstance(permit, Permit)
    r.cancel_query("a")
    assert r.token_counts("p").counts["a"] == 2
    receipt = r.gate.settle(permit.permit_id, 1, Observation((999,)))
    assert r.gate.settle(permit.permit_id, 1, Observation((999,))) == receipt
    assert r.token_counts("p").counts["a"] == 3
    r.assert_invariants()
    r.close_pool("p")
    r.release_pool("p")
    with pytest.raises(ValidationError):
        r.token_counts("p")


def test_eligibility_hint_matches_snapshot_but_never_authorizes_execution():
    r, _ = setup()

    def check(expected):
        assert r.gate.is_eligible("a") is expected
        assert r.gate.query_snapshot("a").eligible is expected

    check(False)
    plan(r, Grant("a", 2))
    check(True)
    plan(r, Hold("a"))
    check(False)
    assert isinstance(r.gate.reserve("a"), Blocked)
    plan(r, Resume("a"))
    check(True)
    permit = r.gate.reserve("a")
    assert isinstance(permit, Permit)
    check(False)
    r.gate.refund(permit.permit_id, "not run")
    check(True)
    r.cancel_query("a")
    check(False)
    with pytest.raises(ValidationError):
        r.gate.is_eligible("unknown")


def test_hold_with_budget_block_and_no_implicit_credit():
    r, _ = setup()
    plan(r, Hold("a"))
    q = r.snapshot("p").queries["a"]
    assert q.blockers == {Blocker.BUDGET, Blocker.POLICY_HOLD}
    plan(r, Resume("a"))
    assert isinstance(r.gate.reserve("a"), Blocked)
    plan(r, Hold("a"), Grant("a", 1))
    assert isinstance(r.gate.reserve("a"), Blocked)


def test_atomic_and_idempotent_plans():
    r, _ = setup()
    snap = r.snapshot("p")
    p = CommandPlan("same", "p", snap.control_version, (Grant("a", 10), Transfer("a", "b", 3)))
    first = r.apply_plan(p)
    assert r.apply_plan(p) == first
    assert r.apply_plan(CommandPlan("same", "p", 0, (Grant("a", 1),))).status is PlanStatus.CONFLICT
    before = r.snapshot("p")
    result = plan(r, Reclaim("a", 2), Grant("b", 100))
    assert result.status is PlanStatus.REJECTED
    assert r.snapshot("p") == before
    assert plan(r, Grant("missing", 1)).status is PlanStatus.REJECTED
    assert plan(r, Grant("a", -1)).status is PlanStatus.REJECTED
    assert plan(r, Transfer("a", "a", 1)).status is PlanStatus.REJECTED


def test_settlement_retry_validation_and_cancel_inflight():
    r, _ = setup()
    plan(r, Grant("a", 3))
    permit = r.gate.reserve("a")
    assert isinstance(permit, Permit)
    with pytest.raises(ValidationError):
        r.gate.settle(permit.permit_id, 2, Observation((1, 2)))
    r.cancel_query("a")
    assert r.snapshot("p").queries["a"].lifecycle is Lifecycle.CLOSING
    assert r.snapshot("p").in_flight == 1
    result = r.gate.settle(permit.permit_id, 1, Observation((123,)))
    assert result.query.lifecycle is Lifecycle.TERMINAL
    assert result.query.consumed == 1
    assert r.gate.settle(permit.permit_id, 1, Observation((123,))) == result
    with pytest.raises(ConflictError):
        r.gate.refund(permit.permit_id, "cannot undo accepted token")
    assert r.snapshot("p").unallocated == 29
    r.assert_invariants()


def test_refund_retry_eos_priority_and_hard_cap():
    r, _ = setup(cap=1)
    plan(r, Grant("a", 1))
    p = r.gate.reserve("a")
    assert isinstance(p, Permit)
    receipt = r.gate.refund(p.permit_id, "not executed")
    assert r.gate.refund(p.permit_id, "not executed") == receipt
    p = r.gate.reserve("a")
    assert isinstance(p, Permit)
    r.cancel_query("a")
    r.gate.settle(p.permit_id, 1, Observation((10,)), Reason.EOS)
    assert r.snapshot("p").queries["a"].terminal_reason is Reason.EOS
    plan(r, Grant("b", 1))
    p = r.gate.reserve("b")
    assert isinstance(p, Permit)
    r.gate.settle(p.permit_id, 1, Observation((10,)))
    assert r.snapshot("p").queries["b"].terminal_reason is Reason.HARD_CAP


def test_versions_and_consumed_preconditions():
    r, _ = setup()
    plan(r, Grant("a", 3))
    snap = r.snapshot("p")
    r.step("fake")
    assert r.snapshot("p").control_version == snap.control_version
    stale = CommandPlan("stale", "p", snap.control_version, (Grant("a", 1),), {"a": 0})
    assert r.apply_plan(stale).status is PlanStatus.CONFLICT
    assert plan(r, Hold("a")).status is PlanStatus.APPLIED
    assert (
        r.apply_plan(CommandPlan("old", "p", snap.control_version, (Resume("a"),))).status
        is PlanStatus.CONFLICT
    )


def test_hot_path_events_preserve_draining_and_held_settlement():
    r, _ = setup()
    plan(r, Grant("a", 3))
    sub = r.subscribe("p")
    permit = r.gate.reserve("a")
    assert isinstance(permit, Permit)
    events = sub.drain()
    assert [event.kind for event in events] == ["permit_reserved"]
    assert events[0].payload["remaining"] == 2
    assert events[0].payload["in_flight"] == 1
    r.gate.settle(permit.permit_id, 1, Observation((101,)))
    events = sub.drain()
    assert [event.kind for event in events] == ["tokens_committed"]
    assert events[0].payload["consumed"] == 1
    assert events[0].payload["in_flight"] == 0

    permit = r.gate.reserve("a")
    assert isinstance(permit, Permit)
    plan(r, Hold("a"))
    assert not r.snapshot("p").queries["a"].quiescent
    sub.drain()
    r.gate.refund(permit.permit_id, "not executed")
    events = sub.drain()
    assert [event.kind for event in events] == ["permit_refunded", "execution_state"]
    assert events[-1].payload["status"] == "held"
    assert events[-1].payload["quiescent"] is True

    plan(r, Resume("a"), Reclaim("a", 1))
    sub.drain()
    permit = r.gate.reserve("a")
    assert isinstance(permit, Permit)
    events = sub.drain()
    assert events[-1].payload["status"] == "budget_draining"
    assert events[-1].payload["quiescent"] is False
    r.gate.settle(permit.permit_id, 1, Observation((102,)))
    events = sub.drain()
    assert events[-1].payload["status"] == "waiting_budget"
    assert events[-1].payload["quiescent"] is True
    r.assert_invariants()


def test_token_event_fast_path_keeps_payload_immutable():
    r, _ = setup()
    plan(r, Grant("a", 2))
    sub = r.subscribe("p")
    permit = r.gate.reserve("a")
    assert isinstance(permit, Permit)
    ids = [42]
    observation = Observation(ids, "delta")
    ids.append(43)
    r.gate.settle(permit.permit_id, 1, observation)
    events = sub.drain()
    assert [e.kind for e in events] == ["permit_reserved", "tokens_committed"]
    for event in events:
        with pytest.raises(TypeError):
            event.payload["consumed"] = 999
    assert events[-1].payload["token_ids"] == (42,)
    assert events[-1].payload["text_delta"] == "delta"
    with pytest.raises(TypeError):
        events[-1].payload["token_ids"][0] = 99
    assert r.gate.settle(permit.permit_id, 1, observation).committed == 1
    assert sub.drain() == ()  # retry must not publish a second event


def test_cross_pool_rejected_and_event_gap():
    r, _ = setup(event_capacity=8)
    r.create_pool(PoolSpec("other", 4, "fake"))
    r.add_query(QuerySpec("foreign", "other", 4), FakeRequest(length=4))
    assert plan(r, Grant("foreign", 1)).status is PlanStatus.REJECTED
    sub = r.subscribe("p", after=0)
    plan(r, Grant("a", 5))
    for _ in range(5):
        r.step("fake")
    with pytest.raises(EventGap):
        sub.drain()


@pytest.mark.parametrize("action", ["grant", "hold", "cancel"])
def test_boundary_races(action):
    for _ in range(20):
        r, _ = setup()
        plan(r, Grant("a", 1))
        barrier = Barrier(2)

        def control(r=r, barrier=barrier):
            barrier.wait()
            if action == "cancel":
                r.cancel_query("a")
            else:
                plan(r, Grant("a", 1) if action == "grant" else Hold("a"))

        def execute(r=r, barrier=barrier):
            barrier.wait()
            permit = r.gate.reserve("a")
            if isinstance(permit, Permit):
                r.gate.settle(permit.permit_id, 1, Observation((99,)))

        with ThreadPoolExecutor(2) as executor:
            futures = [executor.submit(control), executor.submit(execute)]
            for future in futures:
                future.result(timeout=2)
        r.assert_invariants()


@given(st.lists(st.tuples(st.integers(0, 6), st.integers(1, 8)), max_size=100))
@settings(max_examples=100, deadline=None)
def test_random_conservation(actions):
    r, _ = setup(total=60)
    for kind, amount in actions:
        if kind == 0:
            plan(r, Grant("a", amount))
        elif kind == 1:
            plan(r, Reclaim("a", amount))
        elif kind == 2:
            plan(r, Transfer("a", "b", amount))
        elif kind == 3:
            plan(r, Hold("a"))
        elif kind == 4:
            plan(r, Resume("a"))
        elif kind == 5:
            r.step("fake")
        else:
            plan(r, Grant("b", amount))
        r.assert_invariants()


@pytest.mark.parametrize("budget", [True, 1.5, -1])
def test_invalid_pool_budget_types(budget):
    r = VBLRuntime()
    r.register_backend("fake", FakeBackend())
    with pytest.raises(ValidationError):
        r.create_pool(PoolSpec("bad", budget, "fake"))


def test_invalid_retry_is_not_equal_to_a_successful_settlement():
    r, _ = setup()
    plan(r, Grant("a", 1))
    permit = r.gate.reserve("a")
    assert isinstance(permit, Permit)
    r.gate.settle(permit.permit_id, 1, Observation((1,)))
    with pytest.raises(ValidationError):
        r.gate.settle(permit.permit_id, True, Observation((1,)))
    with pytest.raises(ValidationError):
        r.gate.settle(permit.permit_id, 1, Observation((True,)))
    assert r.snapshot("p").consumed == 1
    r.shutdown()


def test_reused_pool_name_does_not_reuse_permit():
    r, _ = setup()
    plan(r, Grant("a", 1))
    old = r.gate.reserve("a")
    assert isinstance(old, Permit)
    r.gate.refund(old.permit_id, "empty")
    r.close_pool("p")
    r.release_pool("p")
    r.create_pool(PoolSpec("p", 10, "fake"))
    r.add_query(QuerySpec("a", "p", 5), FakeRequest())
    plan(r, Grant("a", 1))
    new = r.gate.reserve("a")
    assert isinstance(new, Permit)
    with pytest.raises(ValidationError):
        r.gate.refund(old.permit_id, "empty")
    assert r.snapshot("p").in_flight == 1
    r.gate.refund(new.permit_id, "empty")
    r.shutdown()
