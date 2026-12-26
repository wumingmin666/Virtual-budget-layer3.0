"""Multiple-choice reasoning task (e.g. CommonsenseQA)."""

from __future__ import annotations

from dataclasses import dataclass

from .base import FinalizationSpec, Prompt, PromptBuilder
from .contracts.choice import MultipleChoiceAnswerContract
from .numeric import MathPromptBuilder
from .types import TaskInput

CHOICE_FINAL_TEMPLATE = (
    "Answer the following multiple-choice question step by step. End your response with "
    '"Final Answer: X" where X is the single option letter (A, B, C, D, or E).\n\n'
    "Question:\n{question}"
)
CHOICE_FINALIZATION_INSTRUCTION = (
    "\n\nReturn only the single option letter (A, B, C, D, or E) with no explanation.\n"
    "Final Answer: "
)
CHOICE_ABCDEFGHIJ_TEMPLATE = (
    "Answer the following multiple-choice question step by step. End your response with "
    '"Final Answer: X" where X is the single option letter '
    "(A, B, C, D, E, F, G, H, I, or J).\n\n"
    "Question:\n{question}"
)
CHOICE_ABCDEFGHIJ_FINALIZATION_INSTRUCTION = (
    "\n\nReturn only the single option letter (A, B, C, D, E, F, G, H, I, or J) "
    "with no explanation.\n"
    "Final Answer: "
)


@dataclass(frozen=True)
class MultipleChoiceTask:
    prompt_builder: PromptBuilder = MathPromptBuilder(CHOICE_FINAL_TEMPLATE)
    contract: MultipleChoiceAnswerContract = MultipleChoiceAnswerContract()
    finalization: FinalizationSpec = FinalizationSpec(CHOICE_FINALIZATION_INSTRUCTION)

    def __post_init__(self) -> None:
        if isinstance(self.prompt_builder, MathPromptBuilder):
            template = self.prompt_builder.template
            if "{question}" not in template or "Final Answer:" not in template:
                raise ValueError("multiple-choice prompt and answer format mismatch")

    @classmethod
    def abcde(cls) -> MultipleChoiceTask:
        return cls()

    @classmethod
    def abcdefghij(cls) -> MultipleChoiceTask:
        return cls(
            prompt_builder=MathPromptBuilder(CHOICE_ABCDEFGHIJ_TEMPLATE),
            contract=MultipleChoiceAnswerContract("choice_abcdefghij@1"),
            finalization=FinalizationSpec(CHOICE_ABCDEFGHIJ_FINALIZATION_INSTRUCTION),
        )

    def build_prompt(self, item: TaskInput) -> Prompt:
        if "question" not in item.inputs:
            raise ValueError("multiple-choice task requires question")
        return self.prompt_builder(item)
