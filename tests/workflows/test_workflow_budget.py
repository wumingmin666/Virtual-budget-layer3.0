import pytest
from hypothesis import given
from hypothesis import strategies as st

from vbl_tasks import TaskInput
from vbl_workflows.budget import AnswerBudget, BudgetPlanner


def items(n):
    return tuple(TaskInput(str(i), {"question": "q"}) for i in range(n))


def test_budget_modes():
    p = BudgetPlanner(AnswerBudget.guaranteed(16))
    assert p.plan(items(32), reasoning_hard_cap=256, reasoning_budget=4096).total_budget == 4608
    assert p.plan(items(32), reasoning_hard_cap=256, total_budget=4096).reasoning_budget == 3584
    for kwargs in (
        {},
        {"reasoning_budget": 1, "total_budget": 2},
        {"total_budget": 511},
        {"reasoning_budget": False},
    ):
        with pytest.raises(ValueError):
            p.plan(items(32), reasoning_hard_cap=256, **kwargs)
    with pytest.raises(ValueError):
        BudgetPlanner(AnswerBudget.best_effort(5, 1)).plan(
            items(4), reasoning_hard_cap=1, total_budget=10
        )


@given(
    n=st.integers(1, 30), cap=st.integers(1, 30), amount=st.integers(0, 100), m=st.integers(0, 30)
)
def test_plan_conservation(n, cap, amount, m):
    planner = BudgetPlanner(AnswerBudget.best_effort(amount, cap))
    if amount > n * cap:
        with pytest.raises(ValueError):
            planner.plan(items(n), reasoning_hard_cap=1, total_budget=100)
        return
    plan = planner.plan(items(n), reasoning_hard_cap=1, total_budget=100)
    ids = plan.ids[:m]
    a = plan.allocations(reversed(ids))
    assert a == plan.allocations(ids)
    assert plan.reasoning_budget + plan.answer_budget == 100
    assert sum(a.values()) == min(len(ids) * cap, amount)
    assert all(0 <= v <= cap for v in a.values())
    assert list(a.values()) == sorted(a.values(), reverse=True)
    with pytest.raises(ValueError):
        plan.allocations(["unknown"])
