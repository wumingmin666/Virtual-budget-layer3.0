from __future__ import annotations

from dataclasses import dataclass

from vbl_tasks.types import SampleKey, TaskInput


@dataclass(frozen=True)
class Reference:
    key: SampleKey
    answer: str
    solution: str | None = None


@dataclass(frozen=True)
class Sample:
    task_input: TaskInput
    reference: Reference | None
    line_number: int


@dataclass(frozen=True)
class Batch:
    samples: tuple[Sample, ...]

    @property
    def inputs(self) -> tuple[TaskInput, ...]:
        return tuple(s.task_input for s in self.samples)

    @property
    def references(self) -> tuple[Reference, ...]:
        return tuple(s.reference for s in self.samples if s.reference is not None)
