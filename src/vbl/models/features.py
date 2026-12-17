"""Optional model observations, separate from accepted output observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..errors import ValidationError

LAST_HIDDEN = "post_norm_last_valid_bf16_v1"


@dataclass(frozen=True)
class FeatureSpec:
    width: int
    name: str = LAST_HIDDEN
    dtype: str = "bfloat16"


@dataclass(frozen=True)
class FeatureRequest:
    query_id: str
    expected_consumed: int
    feature: str = LAST_HIDDEN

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
