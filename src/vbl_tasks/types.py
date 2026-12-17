"""Small value types shared across the generation and evaluation boundaries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, order=True)
class SampleKey:
    dataset_id: str
    split: str
    sample_id: str

    def __post_init__(self) -> None:
        if not all(
            isinstance(v, str) and v.strip() for v in (self.dataset_id, self.split, self.sample_id)
        ):
            raise ValueError("dataset_id, split and sample_id must be nonempty strings")


@dataclass(frozen=True)
class TaskInput:
    sample_id: str
    inputs: Mapping[str, str]
    dataset_id: str = "local"
    split: str = "test"

    def __post_init__(self) -> None:
        SampleKey(self.dataset_id, self.split, self.sample_id)
        if not self.inputs or not all(
            isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in self.inputs.items()
        ):
            raise ValueError("expected named, nonempty text inputs")
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))

    @property
    def key(self) -> SampleKey:
        return SampleKey(self.dataset_id, self.split, self.sample_id)


@dataclass(frozen=True)
class AnswerResolution:
    valid: bool
    status: str
    raw: str = ""
    extraction: str = "none"
    canonical: str | None = None
    rendered: str | None = None

    def __post_init__(self) -> None:
        if self.valid != (self.canonical is not None):
            raise ValueError("canonical value required exactly for valid answers")
