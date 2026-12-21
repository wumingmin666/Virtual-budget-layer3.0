"""Scoring can be used in a process without a model or a VBL runtime."""

from __future__ import annotations

import importlib.metadata
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, Protocol

from vbl_tasks import (
    AnswerResolution,
    canonical_math_text,
    normalize_choice_answer,
    normalize_math_answer,
    numeric_value,
)

_LEADING_DOT = re.compile(r"^([-+]?)\.([0-9]+)$")
_MIXED_FRAC = re.compile(r"^([-+]?[0-9]+)\s*\\frac\s*\{([0-9]+)\}\s*\{([0-9]+)\}$")


@dataclass(frozen=True)
class Judgment:
    correct: bool | None
    reason: str | None = None


class Scorer(Protocol):
    def score(self, answer: AnswerResolution, reference: str | None) -> Judgment: ...
    def configuration(self) -> dict[str, object]: ...
    def can_score_reference(self, reference: str | None) -> bool: ...


def _extended_numeric_value(text: str) -> Fraction | None:
    """Parse exact rationals including leading-dot decimals and LaTeX mixed fractions."""
    cleaned = text.strip()
    if m := _LEADING_DOT.fullmatch(cleaned):
        cleaned = f"{m[1]}0.{m[2]}"
    if m := _MIXED_FRAC.fullmatch(cleaned):
        whole = int(m[1])
        num, den = int(m[2]), int(m[3])
        if den == 0:
            return None
        frac = Fraction(num, den)
        return Fraction(whole) - frac if cleaned.startswith("-") else Fraction(whole) + frac
    return numeric_value(cleaned)


def _fractions_close(
    value: Fraction,
    target: Fraction,
    *,
    relative_tolerance: float,
    absolute_tolerance: float,
    strict: bool = False,
) -> bool:
    if strict:
        return value == target
    tolerance = max(
        Fraction(str(absolute_tolerance)),
        Fraction(str(relative_tolerance)) * max(abs(value), abs(target)),
    )
    return abs(value - target) <= tolerance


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

    def can_score_reference(self, reference: str | None) -> bool:
        return reference is not None and numeric_value(reference) is not None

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
        return Judgment(
            _fractions_close(
                value,
                target,
                relative_tolerance=self.relative_tolerance,
                absolute_tolerance=self.absolute_tolerance,
                strict=self.strict,
            )
        )


@dataclass(frozen=True)
class MathScorer:
    """Two-stage math scorer: stdlib normalization/rational check + optional symbolic verify."""

    symbolic_backend: Literal["math_verify", "sympy", "none"] = "math_verify"
    relative_tolerance: float = 1e-4
    absolute_tolerance: float = 1e-8
    timeout_seconds: int = 5
    float_rounding: int = 6

    def __post_init__(self) -> None:
        if self.symbolic_backend not in ("math_verify", "sympy", "none"):
            raise ValueError(f"unsupported symbolic_backend: {self.symbolic_backend!r}")
        for n in (self.relative_tolerance, self.absolute_tolerance):
            if isinstance(n, bool) or not math.isfinite(n) or n < 0:
                raise ValueError("finite nonnegative tolerance required")
        if type(self.timeout_seconds) is not int or self.timeout_seconds < 1:
            raise ValueError("positive integer timeout_seconds required")
        if type(self.float_rounding) is not int or self.float_rounding < 1:
            raise ValueError("positive integer float_rounding required")

    def configuration(self) -> dict[str, object]:
        cfg: dict[str, object] = {
            "method": "math_equivalence",
            "symbolic_backend": self.symbolic_backend,
            "relative_tolerance": self.relative_tolerance,
            "absolute_tolerance": self.absolute_tolerance,
            "timeout_seconds": self.timeout_seconds,
            "float_rounding": self.float_rounding,
        }
        if self.symbolic_backend == "math_verify":
            try:
                cfg["math_verify_version"] = importlib.metadata.version("math-verify")
            except importlib.metadata.PackageNotFoundError:
                cfg["math_verify_version"] = None
        return cfg

    def can_score_reference(self, reference: str | None) -> bool:
        return reference is not None and normalize_math_answer(reference) is not None

    def _verify_math_verify(self, gold: str, pred: str) -> Judgment:
        try:
            from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
        except ImportError as exc:
            raise RuntimeError(
                "MathScorer(symbolic_backend='math_verify') requires the optional "
                "'math-verify' package"
            ) from exc

        extraction = [LatexExtractionConfig(), ExprExtractionConfig()]
        try:
            parsed_gold = parse(
                f"${gold}$", extraction_config=extraction, parsing_timeout=self.timeout_seconds
            )
            parsed_pred = parse(
                f"${pred}$", extraction_config=extraction, parsing_timeout=self.timeout_seconds
            )
            if not parsed_gold or not parsed_pred:
                return Judgment(False, "symbolic_parse_failed")
            # math_verify.verify expects gold first and target prediction second.
            matched = bool(
                verify(
                    parsed_gold,
                    parsed_pred,
                    float_rounding=self.float_rounding,
                    timeout_seconds=self.timeout_seconds,
                )
            )
            return Judgment(matched)
        except Exception:
            return Judgment(False, "symbolic_verify_error")

    def _verify_sympy(self, gold: str, pred: str) -> Judgment:
        try:
            import sympy
            from sympy.parsing.sympy_parser import (
                convert_xor,
                implicit_multiplication_application,
                parse_expr,
                standard_transformations,
            )
        except ImportError as exc:
            raise RuntimeError(
                "MathScorer(symbolic_backend='sympy') requires the optional 'sympy' package"
            ) from exc

        def to_expr(raw: str) -> Any:
            s = raw.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\pi", "pi")
            for _ in range(8):
                nxt = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
                nxt = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", nxt)
                if nxt == s:
                    break
                s = nxt
            transforms = standard_transformations + (
                implicit_multiplication_application,
                convert_xor,
            )
            return parse_expr(
                s, transformations=transforms, local_dict={"pi": sympy.pi, "i": sympy.I}
            )

        try:
            eg, ep = to_expr(gold), to_expr(pred)
            diff = sympy.simplify(eg - ep)
            if diff == 0:
                return Judgment(True)
            if eg.is_number and ep.is_number:
                fg, fp = complex(eg.evalf()), complex(ep.evalf())
                tol = max(self.absolute_tolerance, self.relative_tolerance * max(abs(fg), abs(fp)))
                return Judgment(abs(fg - fp) <= tol)
            return Judgment(False)
        except Exception:
            return Judgment(False, "symbolic_verify_error")

    def score(self, answer: AnswerResolution, reference: str | None) -> Judgment:
        if reference is None:
            return Judgment(None, "missing_reference")
        gold = normalize_math_answer(reference)
        if gold is None:
            return Judgment(None, "invalid_reference")
        if not answer.valid or answer.canonical is None:
            return Judgment(False, "invalid_prediction")
        pred = normalize_math_answer(answer.canonical)
        if pred is None:
            return Judgment(False, "invalid_prediction")

        # Level 1: pure stdlib exact text and exact rational comparison.
        if pred == gold or canonical_math_text(pred) == canonical_math_text(gold):
            return Judgment(True)
        gold_num = _extended_numeric_value(gold)
        pred_num = _extended_numeric_value(pred)
        if gold_num is not None and pred_num is not None:
            return Judgment(
                _fractions_close(
                    pred_num,
                    gold_num,
                    relative_tolerance=self.relative_tolerance,
                    absolute_tolerance=self.absolute_tolerance,
                )
            )

        # Level 2: optional symbolic equivalence.
        if self.symbolic_backend == "none":
            return Judgment(False)
        if self.symbolic_backend == "math_verify":
            return self._verify_math_verify(gold, pred)
        return self._verify_sympy(gold, pred)


@dataclass(frozen=True)
class ChoiceScorer:
    """Exact option-letter scorer for multiple-choice tasks (e.g. CommonsenseQA)."""

    choices: tuple[str, ...] = ("A", "B", "C", "D", "E")

    def __post_init__(self) -> None:
        if isinstance(self.choices, list):
            object.__setattr__(self, "choices", tuple(self.choices))
        if (
            not isinstance(self.choices, tuple)
            or not self.choices
            or any(not isinstance(c, str) or len(c.strip()) != 1 for c in self.choices)
        ):
            raise ValueError("nonempty single-character choices required")
        normalized = tuple(c.strip().upper() for c in self.choices)
        if len(set(normalized)) != len(normalized):
            raise ValueError("duplicate choice labels")
        object.__setattr__(self, "choices", normalized)

    def configuration(self) -> dict[str, object]:
        return {
            "method": "choice_exact",
            "choices": list(self.choices),
        }

    def can_score_reference(self, reference: str | None) -> bool:
        return (
            reference is not None and normalize_choice_answer(reference, self.choices) is not None
        )

    def score(self, answer: AnswerResolution, reference: str | None) -> Judgment:
        if reference is None:
            return Judgment(None, "missing_reference")
        gold = normalize_choice_answer(reference, self.choices)
        if gold is None:
            return Judgment(None, "invalid_reference")
        if not answer.valid or answer.canonical is None:
            return Judgment(False, "invalid_prediction")
        pred = normalize_choice_answer(answer.canonical, self.choices)
        if pred is None:
            return Judgment(False, "invalid_prediction")
        return Judgment(pred == gold)


def build_scorer(config: Mapping[str, Any]) -> Scorer:
    """Construct a Scorer from an evaluation component JSON dictionary."""
    if not isinstance(config, Mapping):
        raise ValueError("evaluation configuration must be a mapping")
    params = dict(config)
    method = params.pop("method", "numeric")
    if method in ("numeric", "numeric_tolerance", "numeric_exact"):
        return NumericScorer(**params)
    if method == "math_equivalence":
        return MathScorer(**params)
    if method == "code_execution":
        from .code_scorer import CodeExecutionScorer

        return CodeExecutionScorer(**params)
    if method == "choice_exact":
        return ChoiceScorer(**params)
    raise ValueError(f"unsupported evaluation method: {method!r}")
