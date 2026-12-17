from __future__ import annotations

import pytest

from vbl import Grant, PoolSpec, QuerySpec, Reason, Reclaim, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import Runner, RunState
from vbl.errors import CapacityError, ValidationError
from vbl_policies import FixedPolicy, run_fixed


@pytest.mark.parametrize(
    "allocations",
    [
        {"a": 2},
        {"a": 2, "b": 1, "c": 0},
        {"a": -1, "b": 1},
        {"a": True, "b": 1},
        {"a": 1.0, "b": 1},
        {"a": 4, "b": 0},
        {"a": 2, "b": 2},
    ],
)
def test_reject_before_submit(allocations, monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(backend, "submit", lambda *a: pytest.fail("submitted invalid batch"))
    with VBLRuntime(backend) as rt, pytest.raises(ValidationError):
        run_fixed(
            rt,
            {"a": FakeRequest(), "b": FakeRequest()},
            total_budget=3,
            hard_cap=3,
            allocations=allocations,
        )


def test_fixed_order_reuse_and_release():
    backend = FakeBackend()
    requests = {"c": FakeRequest(1), "b": FakeRequest(), "a": FakeRequest()}
    with VBLRuntime(backend) as rt:
        batch = run_fixed(rt, requests, total_budget=10, hard_cap=10)
        assert batch.allocations == {"c": 4, "b": 3, "a": 3}
        assert batch.snapshot.consumed == 7 and batch.snapshot.unallocated == 3
        assert batch.queries["c"].reason == Reason.EOS
        assert batch.queries["a"].reason == Reason.BUDGET
        assert batch.state is RunState.COMPLETE
        assert not rt._pools and not backend._states
        batch2 = run_fixed(
            rt, requests, total_budget=10, hard_cap=10, allocations={"a": 1, "b": 2, "c": 0}
        )
        assert batch2.queries["c"].prefill_count == 0
        assert batch2.snapshot.consumed == 3
        assert batch.queries["c"].token_ids == (100,)
        assert backend.step_calls == 5


def test_zero_budget_and_small_pool():
    backend = FakeBackend()
    requests = {"a": FakeRequest(), "b": FakeRequest()}
    with VBLRuntime(backend) as rt:
        result = run_fixed(rt, requests, total_budget=0, hard_cap=1)
        assert result.state is RunState.BUDGET_EXHAUSTED
        assert backend.step_calls == 0
        assert all(q.reason is Reason.BUDGET for q in result.queries.values())
        assert run_fixed(rt, requests, total_budget=1, hard_cap=1).allocations == {"a": 1, "b": 0}
        with pytest.raises(ValidationError):
            run_fixed(rt, requests, total_budget=3, hard_cap=1)


def test_no_implicit_reissue_after_reclaim():
    with VBLRuntime(FakeBackend()) as rt:
        rt.create_pool(PoolSpec("p", 10))
        rt.add_query(QuerySpec("a", "p", 10), FakeRequest())
        rt.apply("p", Grant("a", 3), Reclaim("a", 3))
        with Runner(rt, "p", FixedPolicy({"a": 3})) as runner:
            assert runner.run() is RunState.COMPLETE
        assert rt.snapshot("p").consumed == 0


def test_rollback_on_second_admission_failure():
    backend = FakeBackend(capacity=1)
    with VBLRuntime(backend) as rt:
        with pytest.raises(CapacityError):
            run_fixed(rt, {"a": FakeRequest(), "b": FakeRequest()}, total_budget=4, hard_cap=2)
        assert not rt._pools and not rt._queries and not backend._states
        assert not rt._results and backend.step_calls == 0
        assert (
            run_fixed(rt, {"a": FakeRequest()}, total_budget=1, hard_cap=1).snapshot.consumed == 1
        )


def test_thousand_queries():
    with VBLRuntime(FakeBackend()) as rt:
        batch = run_fixed(
            rt,
            {str(i): FakeRequest(length=i % 17 + 1) for i in range(1000)},
            total_budget=10000,
            hard_cap=32,
        )
        assert batch.snapshot.consumed == sum(min(i % 17 + 1, 10) for i in range(1000))
        assert sum(len(r.token_ids) for r in batch.queries.values()) == batch.snapshot.consumed
        assert not rt._pools and not rt._attached


def test_zero_credit_does_not_use_residency():
    backend = FakeBackend(capacity=1)
    with VBLRuntime(backend) as rt:
        batch = run_fixed(rt, {"a": FakeRequest(), "b": FakeRequest()}, total_budget=1, hard_cap=10)
        assert batch.queries["b"].reason == Reason.BUDGET
        assert batch.queries["b"].prefill_count == 0
        assert not batch.queries["b"].request_identity
