"""Stateless feature and numerical operations. No global model or prediction cache."""

from __future__ import annotations

import math
from collections.abc import Sequence


def check_vector(values: Sequence[float], size: int, *, cdf: bool = False) -> None:
    if len(values) != size or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("invalid probability vector")
    if cdf and any(a > b for a, b in zip(values, values[1:], strict=False)):
        raise ValueError("nonmonotone CDF")
