from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .types import AnswerResolution, TaskInput


@dataclass(frozen=True)
class Prompt:
    content: str
    policy: str = "native_default"
    system_prompt: str | None = None


class PromptBuilder(Protocol):
    def __call__(self, item: TaskInput) -> Prompt: ...


@dataclass(frozen=True)
class FinalizationSpec:
    instruction: str

    def __post_init__(self) -> None:
        if not self.instruction.strip():
            raise ValueError("empty finalization instruction")


class AnswerContract(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def constraint(self) -> tuple[str, str | tuple[str, ...]] | None: ...
    def resolve_reasoning(self, text: str) -> AnswerResolution: ...
    def resolve_final(self, text: str) -> AnswerResolution: ...


class Task(Protocol):
    @property
    def contract(self) -> AnswerContract: ...
    @property
    def finalization(self) -> FinalizationSpec: ...
    def build_prompt(self, item: TaskInput) -> Prompt: ...
