"""General mathematical reasoning task (LaTeX / symbolic / numeric boxed answers)."""

from __future__ import annotations

from dataclasses import dataclass

from .base import FinalizationSpec, Prompt, PromptBuilder
from .contracts.math import MathAnswerContract
from .numeric import MathPromptBuilder
from .types import TaskInput

MATH_BOXED_TEMPLATE = (
    "Solve the following math problem step by step. Put your final answer within \\boxed{{}}.\n\n"
    "Problem:\n{question}"
)
MATH_FINALIZATION_INSTRUCTION = (
    "\n\nGive only the final mathematical answer inside \\boxed{} with no extra explanation.\n"
    "Final Answer: "
)


@dataclass(frozen=True)
class MathTask:
    prompt_builder: PromptBuilder = MathPromptBuilder(MATH_BOXED_TEMPLATE)
    contract: MathAnswerContract = MathAnswerContract()
    finalization: FinalizationSpec = FinalizationSpec(MATH_FINALIZATION_INSTRUCTION)

    def __post_init__(self) -> None:
        if isinstance(self.prompt_builder, MathPromptBuilder):
            template = self.prompt_builder.template
            if "{question}" not in template or r"\boxed" not in template:
                raise ValueError("math prompt and answer format mismatch")

    @classmethod
    def boxed(cls) -> MathTask:
        return cls()

    def build_prompt(self, item: TaskInput) -> Prompt:
        if "question" not in item.inputs:
            raise ValueError("math task requires question")
        return self.prompt_builder(item)
