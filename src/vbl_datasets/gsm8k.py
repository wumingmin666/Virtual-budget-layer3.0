from __future__ import annotations

from pathlib import Path
from typing import Any

from .jsonl import JsonlAdapter


class GSM8KAdapter(JsonlAdapter):
    """Local processed rows or original GSM8K rows with a #### reference."""

    def __init__(self, path: str | Path, *, dataset_id: str | None = None, split: str = "test"):
        super().__init__(
            path,
            dataset_id=dataset_id,
            split=split,
            id_field="problem_id",
            input_fields={"question": "question"},
            answer_field="gold_answer",
            solution_field="answer_text",
        )

    def _fields(self, row: dict[str, Any], line: int) -> tuple[Any, Any, Any]:
        ident = row.get("problem_id", row.get("id", f"line-{line}"))
        if "gold_answer" in row or "answer_text" in row:
            return ident, row.get("gold_answer"), row.get("answer_text")
        solution = row.get("answer")
        if solution is None:
            return ident, None, None
        # A malformed solution is an unscorable reference, never a guessed number.
        _, marker, value = str(solution).rpartition("####")
        answer = value.strip() if marker else ""
        return ident, answer, solution
