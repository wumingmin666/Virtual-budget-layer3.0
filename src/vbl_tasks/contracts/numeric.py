"""Versioned numeric formats shared by the decoder, parser and offline scorer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from ..types import AnswerResolution

_DECIMAL = r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?"
NUMERIC_FINAL_REGEX = rf"{_DECIMAL}(?:/{_DECIMAL})?%?"


def _number(text: str) -> Fraction:
    n = Decimal(text.replace(",", ""))
    # Model output is untrusted. Bound allocation before expanding an exponent.
    if not n.is_finite() or abs(n.adjusted()) > 1000:
        raise ValueError("number outside supported range")
    return Fraction(n)


def numeric_value(value: str) -> Fraction | None:
    text = value.strip()
    if len(text) > 1000:
        return None
    if text.startswith(("$", "£", "€")):
        text = text[1:].strip()
    latex = re.fullmatch(r"\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", text)
    if latex:
        text = f"{latex[1].strip()}/{latex[2].strip()}"
    text = re.sub(r"\s*/\s*", "/", text)
    if not re.fullmatch(NUMERIC_FINAL_REGEX, text):
        return None
    try:
        top, sep, bottom = text.removesuffix("%").partition("/")
        result = _number(top)
        if sep:
            result /= _number(bottom)
        return result / 100 if text.endswith("%") else result
    except (InvalidOperation, ValueError, ZeroDivisionError, OverflowError):
        return None


def _last_boxed(text: str) -> str | None:
    # Track all braces so that \frac{a}{b} inside a box remains intact.
    stack: list[int | None] = []
    last = None
    for match in re.finditer(r"\\boxed\s*\{|[{}]", text):
        token = match[0]
        if token != "}":
            stack.append(None if token == "{" else match.end())
        elif stack:
            start = stack.pop()
            if start is not None:
                last = text[start : match.start()]
    return last


@dataclass(frozen=True)
class NumericAnswerContract:
    name: str = "numeric_boxed@1"

    def __post_init__(self) -> None:
        if self.name not in ("numeric_boxed@1", "numeric_hash@1"):
            raise ValueError("unsupported numeric contract")

    @property
    def constraint(self) -> tuple[str, str]:
        return "regex", NUMERIC_FINAL_REGEX

    @property
    def boxed(self) -> bool:
        return self.name == "numeric_boxed@1"

    def _resolve(self, raw: str, extracted: str | None, method: str) -> AnswerResolution:
        if extracted is None:
            return AnswerResolution(False, "missing" if raw.strip() else "empty", raw)
        value = numeric_value(extracted)
        if value is None:
            return AnswerResolution(False, "invalid_number", raw, method)
        rendered = rf"\boxed{{{value}}}" if self.boxed else f"#### {value}"
        return AnswerResolution(True, "valid", raw, method, str(value), rendered)

    def resolve_reasoning(self, text: str) -> AnswerResolution:
        if self.boxed:
            return self._resolve(text, _last_boxed(text), "last_complete_boxed")
        markers = re.findall(r"####[ \t]*([^\n\r]*)", text)
        return self._resolve(text, markers[-1] if markers else None, "marker")

    def resolve_final(self, text: str) -> AnswerResolution:
        stripped = text.strip()
        if not re.fullmatch(NUMERIC_FINAL_REGEX, stripped):
            return AnswerResolution(False, "invalid_format" if stripped else "empty", text)
        return self._resolve(text, stripped, "full_numeric")
