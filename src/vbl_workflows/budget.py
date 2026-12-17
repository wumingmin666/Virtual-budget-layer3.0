"""Pure, per-batch output budgets. Never consult generated text or labels."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from vbl_tasks import TaskInput


def _amount(value: int | None, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class AnswerBudget:
    mode: str = "none"
    max_tokens: int = 16
    pool_budget: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("none", "guaranteed", "best_effort"):
            raise ValueError("unsupported answer mode")
        _amount(self.max_tokens, "max_tokens", 1)
        if self.mode == "best_effort":
            _amount(self.pool_budget, "pool_budget")
        elif self.pool_budget is not None:
            raise ValueError("shared budget only applies to best_effort")

    @classmethod
    def none(cls) -> AnswerBudget:
        return cls()

    @classmethod
    def guaranteed(cls, max_tokens: int = 16) -> AnswerBudget:
        return cls("guaranteed", max_tokens)

    @classmethod
    def best_effort(cls, pool_budget: int, max_tokens: int = 16) -> AnswerBudget:
        return cls("best_effort", max_tokens, pool_budget)

    def reserve(self, count: int) -> int:
        limit = count * self.max_tokens
        if self.mode == "guaranteed":
            return limit
        shared = self.pool_budget or 0
        if shared > limit:
            raise ValueError("shared budget exceeds sum of answer caps")
        return shared


@dataclass(frozen=True)
class BudgetPlan:
    inputs: tuple[TaskInput, ...]
    spec: AnswerBudget
    reasoning_hard_cap: int
    reasoning_budget: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", tuple(self.inputs))
        if not self.inputs or any(not isinstance(x, TaskInput) for x in self.inputs):
            raise ValueError("nonempty TaskInput batch required")
        if len({(x.dataset_id, x.split) for x in self.inputs}) != 1 or len(set(self.ids)) != len(
            self.inputs
        ):
            raise ValueError("mixed dataset/split or duplicate sample ID")
        _amount(self.reasoning_hard_cap, "reasoning_hard_cap", 1)
        _amount(self.reasoning_budget, "reasoning_budget")
        self.spec.reserve(len(self.inputs))

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(x.sample_id for x in self.inputs)

    @property
    def answer_budget(self) -> int:
        return self.spec.reserve(len(self.inputs))

    @property
    def total_budget(self) -> int:
        return self.reasoning_budget + self.answer_budget

    def allocations(self, candidates: Iterable[str]) -> dict[str, int]:
        ids = sorted(candidates)
        if len(set(ids)) != len(ids) or not set(ids).issubset(self.ids):
            raise ValueError("duplicate or unknown answer candidate")
        if not ids:
            return {}
        usable = min(self.answer_budget, len(ids) * self.spec.max_tokens)
        base, extra = divmod(usable, len(ids))
        return {sid: base + int(i < extra) for i, sid in enumerate(ids)}


@dataclass(frozen=True)
class BudgetPlanner:
    spec: AnswerBudget = AnswerBudget()

    def plan(
        self,
        inputs: Iterable[TaskInput],
        *,
        reasoning_hard_cap: int,
        total_budget: int | None = None,
        reasoning_budget: int | None = None,
    ) -> BudgetPlan:
        if (total_budget is None) == (reasoning_budget is None):
            raise ValueError("specify exactly one of total_budget and reasoning_budget")
        items = tuple(inputs)
        if total_budget is not None:
            reasoning_budget = _amount(total_budget, "total_budget") - self.spec.reserve(len(items))
            if reasoning_budget < 0:
                raise ValueError("total budget cannot cover answer reserve")
        return BudgetPlan(
            items, self.spec, reasoning_hard_cap, _amount(reasoning_budget, "reasoning_budget")
        )
