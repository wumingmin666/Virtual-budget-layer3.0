"""Scoring can be used in a process without a model or a VBL runtime."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol

from vbl_tasks import AnswerResolution, numeric_value


@dataclass(frozen=True)
class Judgment:
    correct: bool | None
    reason: str | None = None


class Scorer(Protocol):
    def score(self, answer: AnswerResolution, reference: str | None) -> Judgment: ...
    def configuration(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class NumericScorer:
    relative_tolerance: float = 1e-4
    absolute_tolerance: float = 1e-8
    strict: bool = False

    def __post_init__(self) -> None:
        for n in (self.relative_tolerance, self.absolute_tolerance):
            if isinstance(n, bool) or not math.isfinite(n) or n < 0:
                raise ValueError("finite nonnegative tolerance required")

    def configuration(self) -> dict[str, object]:
        return {
            "method": "numeric_exact" if self.strict else "numeric_tolerance",
            "relative_tolerance": self.relative_tolerance,
            "absolute_tolerance": self.absolute_tolerance,
        }

    def score(self, answer: AnswerResolution, reference: str | None) -> Judgment:
        if reference is None:
            return Judgment(None, "missing_reference")
        target = numeric_value(reference)
        if target is None:
            return Judgment(None, "invalid_reference")
        if not answer.valid or answer.canonical is None:
            return Judgment(False, "invalid_prediction")
        # Only rational strings are canonical. Never expand exponents from a saved file.
        if not re.fullmatch(r"-?[0-9]{1,4000}(?:/[1-9][0-9]{0,3999})?", answer.canonical):
            raise ValueError("invalid canonical numeric answer")
        value = Fraction(answer.canonical)
        if self.strict:
            return Judgment(value == target)
        tolerance = max(
            Fraction(str(self.absolute_tolerance)),
            Fraction(str(self.relative_tolerance)) * max(abs(value), abs(target)),
        )
        return Judgment(abs(value - target) <= tolerance)
