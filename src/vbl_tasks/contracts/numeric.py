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
        if self.name not in ("numeric_boxed@1", "numeric_hash@1", "numeric_final@1"):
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
        if self.name == "numeric_final@1":
            rendered = f"Final Answer: {value}"
        return AnswerResolution(True, "valid", raw, method, str(value), rendered)

    def resolve_reasoning(self, text: str) -> AnswerResolution:
        if self.name == "numeric_final@1":
            return self.resolve_boundary(text, eos=True)
        if self.boxed:
            return self._resolve(text, _last_boxed(text), "last_complete_boxed")
        markers = re.findall(r"####[ \t]*([^\n\r]*)", text)
        return self._resolve(text, markers[-1] if markers else None, "marker")

    def resolve_final(self, text: str) -> AnswerResolution:
        stripped = text.strip()
        if not re.fullmatch(NUMERIC_FINAL_REGEX, stripped):
            return AnswerResolution(False, "invalid_format" if stripped else "empty", text)
        return self._resolve(text, stripped, "full_numeric")

    def resolve_boundary(self, text: str, *, eos: bool) -> AnswerResolution:
        if self.name != "numeric_final@1":
            return self.resolve_reasoning(text)
        # Only remove paired emphasis. Never join digits separated by operators.
        clean = re.sub(r"(\*\*|__|~~|\x60)([^\n]+?)\1", r" \2 ", text)
        clean = re.sub(r"\\[()\[\]]", " ", clean).replace(r"\$", "$")
        candidates = []
        for match in _MARKER.finditer(clean):
            if match["box"]:
                expr = match["box_value"]
                method = "boxed"
                end = match.end()
            else:
                tail = clean[match.end() :].lstrip()
                if tail.startswith(r"\boxed"):
                    continue
                expr = tail.partition("\n")[0].strip()
                end = len(clean) - len(tail) + len(tail.partition("\n")[0])
                method = "hash" if match["hash"] else "final_answer"
            expr = _UNIT.sub("", expr.strip().removesuffix(".")).strip()
            if expr.startswith("$") and expr.endswith("$"):
                expr = expr[1:-1]
            candidates.append((expr, method, end))
        if not candidates:
            return self._resolve(text, None, "none")
        expr, method, end = candidates[-1]
        rest = clean[end:].strip()
        if rest not in ("", ".", "$", "$."):
            return AnswerResolution(False, "ambiguous", text, method)
        if not eos and method != "boxed" and not text.rstrip(" \t").endswith("\n"):
            return AnswerResolution(False, "incomplete", text, method)
        values = {numeric_value(x) for x, _, _ in candidates}
        if len(values) > 1 or re.search(r"(?i)\bor\b", expr):
            return AnswerResolution(False, "ambiguous", text, method)
        return self._resolve(text, expr, method)


_MARKER = re.compile(
    r"(?im)^[ \t]*(?:(?:the[ \t]+)?(?:final[ \t]+)?answer[ \t]*(?:[:：]|is\b[ \t]*:?)"
    r"|(?P<hash>####))"
    r"|(?P<box>\\boxed\s*\{(?P<box_value>(?:[^{}]|\{[^{}]*\})*)\})"
)
_UNIT = re.compile(
    r"(?i)\s+(?:dollars?|cents?|apples?|gallons?|seconds?|minutes?|hours?|days?|years?|miles?|pounds?|people|animals|marbles|books|tickets|cookies|feet|meters?|students?|shirts?|balls?|boxes|pieces|units?)$"
)
