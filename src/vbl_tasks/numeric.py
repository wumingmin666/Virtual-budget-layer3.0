from __future__ import annotations

from dataclasses import dataclass

from .base import FinalizationSpec, Prompt, PromptBuilder
from .contracts import NumericAnswerContract
from .types import TaskInput

BOXED_TEMPLATE = (
    "Solve the following math problem step by step. End your response with one "
    "complete boxed numerical answer. Do not put units inside the box.\n\nProblem:\n{question}"
)
HASH_TEMPLATE = (
    "Solve the following math problem. End with #### followed by the number."
    "\n\nProblem:\n{question}"
)
INSTRUCTION = (
    "\n\nReturn the final numerical value only, with no words, units, or formatting.\nAnswer: "
)


@dataclass(frozen=True)
class MathPromptBuilder:
    template: str = BOXED_TEMPLATE
    policy: str = "native_default"
    system_prompt: str | None = None

    def __call__(self, item: TaskInput) -> Prompt:
        return Prompt(self.template.format_map(item.inputs), self.policy, self.system_prompt)


@dataclass(frozen=True)
class NumericTask:
    prompt_builder: PromptBuilder = MathPromptBuilder()
    contract: NumericAnswerContract = NumericAnswerContract()
    finalization: FinalizationSpec = FinalizationSpec(INSTRUCTION)

    def __post_init__(self) -> None:
        if isinstance(self.prompt_builder, MathPromptBuilder):
            template = self.prompt_builder.template
            if (
                "{question}" not in template
                or ("####" in template) != (self.contract.name == "numeric_hash@1")
                or (self.contract.name == "numeric_final@1" and "Final Answer:" not in template)
            ):
                raise ValueError("math prompt and answer format mismatch")

    @classmethod
    def boxed(cls) -> NumericTask:
        return cls()

    @classmethod
    def hash_numeric(cls) -> NumericTask:
        return cls(MathPromptBuilder(HASH_TEMPLATE), NumericAnswerContract("numeric_hash@1"))

    def build_prompt(self, item: TaskInput) -> Prompt:
        if "question" not in item.inputs:
            raise ValueError("numeric task requires question")
        return self.prompt_builder(item)
