"""Backend-neutral structured-output constraints."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True, slots=True)
class StructuredOutputConstraint:
    """One serializable constraint understood by a capable generation backend."""

    kind: str
    value: str | tuple[str, ...] | dict[str, Any]

    def __post_init__(self) -> None:
        if self.kind not in ("regex", "choice", "json", "grammar"):
            raise ValueError("unsupported structured-output constraint")
        if self.kind == "choice":
            if (
                not isinstance(self.value, tuple)
                or not self.value
                or any(not isinstance(item, str) or not item for item in self.value)
            ):
                raise ValueError("choice constraint requires nonempty string choices")
        elif self.kind == "json":
            if not isinstance(self.value, (str, dict)) or not self.value:
                raise ValueError("json constraint requires a nonempty schema")
        elif not isinstance(self.value, str) or not self.value:
            raise ValueError(f"{self.kind} constraint requires a nonempty string")

    def to_dict(self) -> dict[str, Any]:
        value: Any = list(self.value) if isinstance(self.value, tuple) else self.value
        return {"kind": self.kind, "value": value}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> StructuredOutputConstraint:
        if not isinstance(value, dict) or set(value) != {"kind", "value"}:
            raise ValueError("constraint requires exactly kind and value")
        payload = value["value"]
        if value["kind"] == "choice":
            if not isinstance(payload, list):
                raise ValueError("choice constraint value must be a list")
            payload = tuple(payload)
        return cls(str(value["kind"]), payload)


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str | None = None
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    ignore_eos: bool = False
    prompt_token_ids: tuple[int, ...] | None = None
    output_constraint: StructuredOutputConstraint | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.temperature) or self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("invalid sampling parameters")
        if type(self.ignore_eos) is not bool:
            raise ValueError("ignore_eos must be a boolean")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("invalid seed")
        if self.prompt is not None and (not isinstance(self.prompt, str) or not self.prompt):
            raise ValueError("empty or invalid prompt")
        if self.output_constraint is not None and not isinstance(
            self.output_constraint, StructuredOutputConstraint
        ):
            raise ValueError("invalid structured output constraint")
        if (self.prompt is None) == (self.prompt_token_ids is None):
            raise ValueError("exactly one of prompt or prompt_token_ids is required")
        if self.prompt_token_ids is not None:
            if not self.prompt_token_ids or any(
                type(token) is not int or token < 0 for token in self.prompt_token_ids
            ):
                raise ValueError("prompt_token_ids must be nonempty non-negative integers")
            object.__setattr__(self, "prompt_token_ids", tuple(self.prompt_token_ids))
