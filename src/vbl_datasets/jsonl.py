"""Streaming source adapters. Only explicitly mapped fields cross into TaskInput."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from vbl_tasks.types import TaskInput

from .types import Batch, Reference, Sample


class JsonlAdapter:
    def __init__(
        self,
        path: str | Path,
        *,
        dataset_id: str | None = None,
        split: str = "test",
        id_field: str = "id",
        input_fields: Mapping[str, str] | None = None,
        answer_field: str | None = "solution",
        solution_field: str | None = None,
    ):
        self.path = Path(path)
        self.dataset_id = self.path.stem if dataset_id is None else dataset_id
        self.split = split
        self.id_field = id_field
        self.input_fields = (
            dict(input_fields) if input_fields is not None else {"question": "problem"}
        )
        self.answer_field = answer_field
        self.solution_field = solution_field
        if not self.input_fields or {id_field, *self.input_fields.values()} & {
            answer_field,
            solution_field,
        }:
            raise ValueError("input fields and labels must be separate")

    def _fields(self, row: dict[str, Any], line: int) -> tuple[Any, Any, Any]:
        return (
            row.get(self.id_field),
            row.get(self.answer_field) if self.answer_field else None,
            row.get(self.solution_field) if self.solution_field else None,
        )

    def __iter__(self) -> Iterator[Sample]:
        seen: set[str] = set()
        with self.path.open(encoding="utf-8") as source:
            for line, text in enumerate(source, 1):
                if not text.strip():
                    continue
                try:
                    row = json.loads(text, parse_float=str)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    ident, answer, solution = self._fields(row, line)
                    if type(ident) not in (int, str) or not str(ident).strip():
                        raise ValueError("invalid sample ID")
                    sid = str(ident)
                    if sid in seen:
                        raise ValueError(f"duplicate ID {sid}")
                    seen.add(sid)
                    inputs = {k: row[v] for k, v in self.input_fields.items()}
                    task_input = TaskInput(sid, inputs, self.dataset_id, self.split)
                    reference = (
                        None
                        if answer is None
                        else Reference(
                            task_input.key, str(answer), None if solution is None else str(solution)
                        )
                    )
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{self.path}:{line}: {exc}") from exc
                yield Sample(task_input, reference, line)
        if not seen:
            raise ValueError(f"{self.path}: empty dataset")

    def iter_batches(self, batch_size: int) -> Iterator[Batch]:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        batch: list[Sample] = []
        for sample in self:
            batch.append(sample)
            if len(batch) == batch_size:
                yield Batch(tuple(batch))
                batch.clear()
        if batch:
            yield Batch(tuple(batch))
