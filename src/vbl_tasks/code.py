"""Function-level Python code generation task (e.g. MBPP)."""

from __future__ import annotations

from dataclasses import dataclass

from .base import FinalizationSpec, Prompt, PromptBuilder
from .contracts.code import CodeAnswerContract
from .numeric import MathPromptBuilder
from .types import TaskInput

CODE_PYTHON_TEMPLATE = (
    "Write a Python function to solve the following problem. Put your final self-contained "
    "Python solution inside a single ```python ... ``` code block.\n\n"
    "Problem:\n{question}"
)
CODE_FINALIZATION_INSTRUCTION = (
    "\n\nOutput only the complete, self-contained Python solution with no explanation:\n```python\n"
)


@dataclass(frozen=True)
class CodeTask:
    prompt_builder: PromptBuilder = MathPromptBuilder(CODE_PYTHON_TEMPLATE)
    contract: CodeAnswerContract = CodeAnswerContract()
    finalization: FinalizationSpec = FinalizationSpec(CODE_FINALIZATION_INSTRUCTION)

    def __post_init__(self) -> None:
        if isinstance(self.prompt_builder, MathPromptBuilder):
            template = self.prompt_builder.template
            if "{question}" not in template or "```python" not in template:
                raise ValueError("code prompt and answer format mismatch")

    @classmethod
    def python(cls) -> CodeTask:
        return cls()

    def build_prompt(self, item: TaskInput) -> Prompt:
        if "question" not in item.inputs:
            raise ValueError("code task requires question")
        return self.prompt_builder(item)
