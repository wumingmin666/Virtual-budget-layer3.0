"""Optional model observations, separate from accepted output observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ..errors import ValidationError

LAST_HIDDEN = "post_norm_last_valid_bf16_v1"


Boundary = Literal["prompt_end", "committed_prefix"]


@dataclass(frozen=True)
class FeatureSpec:
    """One versioned representation. Width counts scalars in one token's feature row."""

    width: int
    name: str = LAST_HIDDEN
    dtype: str = "bfloat16"
    boundaries: tuple[Boundary, ...] = ("prompt_end", "committed_prefix")

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width < 1:
            raise ValidationError("feature width must be a positive integer")
        if (
            not self.name
            or not self.dtype
            or (self.name == LAST_HIDDEN and self.dtype != "bfloat16")
        ):
            raise ValidationError("invalid feature name or precision")
        if (
            not self.boundaries
            or not isinstance(self.boundaries, tuple)
            or any(b not in ("prompt_end", "committed_prefix") for b in self.boundaries)
            or len(set(self.boundaries)) != len(self.boundaries)
        ):
            raise ValidationError("invalid observation boundaries")

    def identity(self) -> dict[str, str | int]:
        """Feature content independent of which boundaries a particular engine supports."""
        return {"name": self.name, "width": self.width, "dtype": self.dtype}


@dataclass(frozen=True)
class FeatureRequirement:
    """What a scheduling method needs from a generation backend."""

    boundaries: tuple[Boundary, ...]
    width: int | None = None
    name: str = LAST_HIDDEN
    dtype: str = "bfloat16"
    sample_recovery: bool = True

    def __post_init__(self) -> None:
        FeatureSpec(1 if self.width is None else self.width, self.name, self.dtype, self.boundaries)
        if type(self.sample_recovery) is not bool:
            raise ValidationError("invalid recovery requirement")

    def matches(self, spec: FeatureSpec) -> bool:
        return (
            spec.name == self.name
            and spec.dtype == self.dtype
            and (self.width is None or self.width == spec.width)
            and set(self.boundaries).issubset(spec.boundaries)
        )


@dataclass(frozen=True)
class FeatureRequest:
    query_id: str
    expected_consumed: int
    feature: str = LAST_HIDDEN

    @property
    def boundary(self) -> Boundary:
        return "prompt_end" if self.expected_consumed == 0 else "committed_prefix"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.query_id, str)
            or not self.query_id
            or not isinstance(self.feature, str)
            or not self.feature
            or type(self.expected_consumed) is not int
            or self.expected_consumed < 0
        ):
            raise ValidationError("invalid observation key")


class FeatureBatch:
    """Ordered, isolated copy. The owner releases its reference at the decision boundary."""

    def __init__(
        self,
        rows: tuple[FeatureRequest, ...],
        positions: tuple[int, ...],
        values: Any,
        *,
        hits: int = 0,
        input_tokens: int = 0,
    ):
        if len(rows) != len(positions) or len(rows) != len(values) or any(p < 0 for p in positions):
            raise ValidationError("invalid observation dimensions")
        self.rows = rows
        self.positions = positions
        self.hits = hits
        self.input_tokens = input_tokens
        self._values = values

    @property
    def values(self) -> Any:
        if self._values is None:
            raise ValidationError("expired model features")
        return self._values

    def close(self) -> None:
        self._values = None

    def __enter__(self) -> FeatureBatch:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class FeatureProvider(Protocol):
    def observe(self, rows: tuple[FeatureRequest, ...]) -> FeatureBatch: ...
