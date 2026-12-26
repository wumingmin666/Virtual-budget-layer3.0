"""Versioned multiple-choice answer contracts using Python standard library only."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..types import AnswerResolution

DEFAULT_CHOICES: tuple[str, ...] = ("A", "B", "C", "D", "E")
_CONTRACT_CHOICES: dict[str, tuple[str, ...]] = {
    "choice_abcd@1": ("A", "B", "C", "D"),
    "choice_abcde@1": DEFAULT_CHOICES,
    "choice_abcdefghij@1": ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J"),
}

_MARKER = re.compile(
    r"(?im)^[ \t]*(?:(?:#{1,6}|>)[ \t]+)?"
    r"(?:(?:the[ \t]+)?(?:final[ \t]+)?answer[ \t]*(?:[:：]|is\b[ \t]*:?))"
    r"|(?P<box>\\boxed\s*\{(?P<box_value>(?:[^{}]|\{[^{}]*\})*)\})"
)
_TEXT_WRAP = re.compile(r"^\\(?:text|mathrm|textbf|mathbf|mbox)\s*\{([^{}]*)\}$")
_OPTION_PREFIX = re.compile(r"(?i)^(?:(?:the\s+)?(?:option|choice|letter)\s+)")
_FINAL_PREFIX = re.compile(r"(?is)^(?:(?:the\s+)?(?:final\s+)?answer\s*(?:[:：]|is\b\s*:?)\s*)")


def _strip_wrappers(text: str) -> str:
    s = text.strip()
    for _ in range(4):
        prev = s
        s = re.sub(r"^\*\*(.+?)\*\*$", r"\1", s).strip()
        s = re.sub(r"^__(.+?)__$", r"\1", s).strip()
        s = re.sub(r"^`(.+?)`$", r"\1", s).strip()
        if len(s) >= 2 and s.startswith("$") and s.endswith("$") and s.count("$") == 2:
            s = s[1:-1].strip()
        if m := _TEXT_WRAP.fullmatch(s):
            s = m.group(1).strip()
        if s == prev:
            break
    return s


def normalize_choice_answer(value: str, choices: tuple[str, ...] = DEFAULT_CHOICES) -> str | None:
    """Strictly normalize a single option letter (e.g. 'B', '(B)', 'Option B', 'B.')."""
    if not isinstance(value, str):
        return None
    allowed = frozenset(c.upper() for c in choices)
    text = _strip_wrappers(value)
    if not text or len(text) > 128:
        return None
    text = _OPTION_PREFIX.sub("", text).strip()
    text = _strip_wrappers(text)
    if m := re.fullmatch(r"[\(\[]?\s*([A-Za-z])\s*[\)\]]?[\.\:：]?", text):
        letter = m.group(1).upper()
        return letter if letter in allowed else None
    return None


def _extract_leading_choice(expr: str, choices: tuple[str, ...]) -> str | None:
    """Allow 'B. library' or '(B) library' on an explicit final-answer line without ambiguity."""
    strict = normalize_choice_answer(expr, choices)
    if strict is not None:
        return strict
    if re.search(r"(?i)\bor\b", expr):
        return None
    cleaned = _OPTION_PREFIX.sub("", _strip_wrappers(expr)).strip()
    if m := re.match(r"^(?:\(([A-Za-z])\)|\[([A-Za-z])\]|([A-Za-z])[\.\)\:：])(?:\s+|$)", cleaned):
        letter = (m.group(1) or m.group(2) or m.group(3)).upper()
        if letter in frozenset(c.upper() for c in choices):
            return letter
    return None


@dataclass(frozen=True)
class MultipleChoiceAnswerContract:
    name: str = "choice_abcde@1"

    def __post_init__(self) -> None:
        if self.name not in _CONTRACT_CHOICES:
            raise ValueError(f"unsupported multiple-choice contract: {self.name!r}")

    @property
    def choices(self) -> tuple[str, ...]:
        return _CONTRACT_CHOICES[self.name]

    @property
    def constraint(self) -> tuple[str, tuple[str, ...]]:
        return "choice", self.choices

    def _resolve(self, raw: str, extracted: str | None, method: str) -> AnswerResolution:
        if extracted is None:
            return AnswerResolution(False, "missing" if raw.strip() else "empty", raw)
        letter = normalize_choice_answer(extracted, self.choices)
        if letter is None:
            return AnswerResolution(False, "invalid_choice", raw, method)
        return AnswerResolution(True, "valid", raw, method, letter, f"Final Answer: {letter}")

    def resolve_reasoning(self, text: str) -> AnswerResolution:
        return self.resolve_boundary(text, eos=True)

    def resolve_boundary(self, text: str, *, eos: bool) -> AnswerResolution:
        if not text.strip():
            return AnswerResolution(False, "empty", text)
        clean = re.sub(r"(\*\*|__|~~|\x60)([^\n]+?)\1", r" \2 ", text)
        clean = re.sub(r"\\[()\[\]]", " ", clean)
        candidates: list[tuple[str | None, str, int, str]] = []
        for match in _MARKER.finditer(clean):
            if match["box"]:
                expr = match["box_value"].strip()
                method = "boxed"
                end = match.end()
                letter = normalize_choice_answer(expr, self.choices)
            else:
                same_line = clean[match.end() :].partition("\n")[0].strip()
                if not same_line and match.group(0).lstrip().startswith("#"):
                    continue
                tail = clean[match.end() :].lstrip()
                if tail.startswith(r"\boxed"):
                    continue
                line = tail.partition("\n")[0].strip()
                expr = line
                end = len(clean) - len(tail) + len(tail.partition("\n")[0])
                method = "final_answer"
                letter = _extract_leading_choice(expr, self.choices)
            candidates.append((letter, method, end, expr))
        if not candidates:
            return AnswerResolution(False, "missing", text)
        letter, method, end, expr = candidates[-1]
        rest = clean[end:].strip()
        if rest not in ("", ".", ")", "$", "$."):
            return AnswerResolution(False, "ambiguous", text, method)
        if not eos and method != "boxed" and not text.rstrip(" \t").endswith("\n"):
            return AnswerResolution(False, "incomplete", text, method)
        resolved_set = {c[0] for c in candidates}
        if len(resolved_set) > 1 or re.search(r"(?i)\bor\b", expr):
            return AnswerResolution(False, "ambiguous", text, method)
        if letter is None:
            return AnswerResolution(False, "invalid_choice", text, method)
        return self._resolve(text, letter, method)

    def resolve_final(self, text: str) -> AnswerResolution:
        stripped = text.strip()
        if not stripped:
            return AnswerResolution(False, "empty", text)
        strict = normalize_choice_answer(stripped, self.choices)
        if strict is not None:
            return self._resolve(text, strict, "final_choice")
        cleaned = _FINAL_PREFIX.sub("", stripped).strip()
        if "\n" in cleaned:
            cleaned = cleaned.split("\n", 1)[0].strip()
        letter = _extract_leading_choice(cleaned, self.choices)
        if letter is not None:
            return self._resolve(text, letter, "final_choice_line")
        return AnswerResolution(False, "invalid_choice", text, "final_raw")
