"""Versioned math expression contracts using Python standard library only."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..types import AnswerResolution

_MAX_LENGTH = 1000
_SPACING_CMD = re.compile(
    r"(?<!\\)\\(?:quad|qquad|enspace|thinspace|medspace|thickspace)(?![A-Za-z])|(?<!\\)\\[,!;: ]"
)
_DISPLAY_CMD = re.compile(r"\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle)\b")
_LEFT_RIGHT = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr)(?![A-Za-z])")
_FRAC_VARIANT = re.compile(r"\\(?:d|t|c)frac(?![A-Za-z])")
_SHORT_FRAC_2 = re.compile(r"\\frac\s*([0-9A-Za-z])\s*([0-9A-Za-z])")
_SHORT_FRAC_L = re.compile(r"\\frac\s*([0-9A-Za-z])\s*\{")
_SHORT_FRAC_R = re.compile(r"\\frac\s*(\{[^{}]*\})\s*([0-9A-Za-z])")
_SHORT_SQRT = re.compile(r"\\sqrt\s*([0-9A-Za-z])")
_FINAL_PREFIX = re.compile(r"(?is)^(?:(?:the\s+)?(?:final\s+)?answer\s*(?:[:：]|is\b\s*:?)\s*)")


def _is_escaped(text: str, index: int) -> bool:
    slashes = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        slashes += 1
        pos -= 1
    return (slashes % 2) == 1


def _braces_balanced(text: str) -> bool:
    depth = 0
    for i, ch in enumerate(text):
        if ch in "{}" and not _is_escaped(text, i):
            depth += 1 if ch == "{" else -1
            if depth < 0:
                return False
    return depth == 0


def _unwrap_math_delimiters(text: str) -> str:
    while True:
        s = text.strip()
        if len(s) >= 4 and s.startswith("$$") and s.endswith("$$"):
            text = s[2:-2]
        elif len(s) >= 2 and s.startswith("$") and s.endswith("$") and s.count("$") == 2:
            text = s[1:-1]
        elif len(s) >= 4 and s.startswith(r"\(") and s.endswith(r"\)"):
            text = s[2:-2]
        elif len(s) >= 4 and s.startswith(r"\[") and s.endswith(r"\]"):
            text = s[2:-2]
        else:
            return s


def _last_complete_boxed(text: str) -> str | None:
    """Return the content of the last complete \\boxed{...} (or single-token \\boxed x)."""
    last: str | None = None
    i = 0
    n = len(text)
    while i < n:
        match = re.search(r"\\boxed(?:\s*\{|\s+([0-9A-Za-z]))", text[i:])
        if not match:
            break
        if match.group(1) is not None:
            last = match.group(1)
            i += match.end()
            continue
        start = i + match.end()
        depth = 1
        j = start
        while j < n and depth > 0:
            ch = text[j]
            if ch in "{}" and not _is_escaped(text, j):
                depth += 1 if ch == "{" else -1
            j += 1
        if depth == 0:
            last = text[start : j - 1]
            i = j
        else:
            # Unclosed \boxed{...; stop advancing past start so nested earlier boxes aren't missed.
            i = start
    return last


def normalize_math_answer(value: str) -> str | None:
    """Conservative, lossless LaTeX normalization shared by contract and scorer."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > _MAX_LENGTH:
        return None
    text = _unwrap_math_delimiters(text)
    # Strip a single trailing sentence period (e.g. \boxed{42.}), keeping ellipsis intact.
    if text.endswith(".") and not text.endswith("..."):
        text = text[:-1].strip()
    text = _unwrap_math_delimiters(text)
    if not text or len(text) > _MAX_LENGTH or not _braces_balanced(text):
        return None
    text = _DISPLAY_CMD.sub("", text)
    text = _LEFT_RIGHT.sub("", text)
    text = _FRAC_VARIANT.sub(r"\\frac", text)
    text = _SHORT_FRAC_2.sub(r"\\frac{\1}{\2}", text)
    text = _SHORT_FRAC_L.sub(r"\\frac{\1}{", text)
    text = _SHORT_FRAC_R.sub(r"\\frac\1{\2}", text)
    text = _SHORT_SQRT.sub(r"\\sqrt{\1}", text)
    text = _SPACING_CMD.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    if not text or len(text) > _MAX_LENGTH or not _braces_balanced(text):
        return None
    return text


def canonical_math_text(value: str) -> str:
    """Strict text-level key for fast exact equality checks."""
    text = value.strip()
    # Unwrap simple \text{...} / \mathrm{...} / \textbf{...} wrappers.
    text = re.sub(r"\\(?:text|mathrm|textbf|mbox)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\^\s*(?:\{\s*\\circ\s*\}|\\circ)", "", text).replace("°", "")
    text = re.sub(r"\s+", "", text)
    return text.casefold()


@dataclass(frozen=True)
class MathAnswerContract:
    name: str = "math_boxed@1"

    def __post_init__(self) -> None:
        if self.name != "math_boxed@1":
            raise ValueError("unsupported math contract")

    @property
    def constraint(self) -> tuple[str, str | tuple[str, ...]] | None:
        # General math answers (LaTeX fractions, radicals, intervals, matrices, text)
        # cannot be constrained by a single numeric regex; finalization uses prompt_only.
        return None

    def _resolve(self, raw: str, extracted: str | None, method: str) -> AnswerResolution:
        if extracted is None:
            return AnswerResolution(False, "missing" if raw.strip() else "empty", raw)
        canonical = normalize_math_answer(extracted)
        if canonical is None:
            return AnswerResolution(False, "invalid_math", raw, method)
        return AnswerResolution(True, "valid", raw, method, canonical, rf"\boxed{{{canonical}}}")

    def resolve_reasoning(self, text: str) -> AnswerResolution:
        return self._resolve(text, _last_complete_boxed(text), "last_complete_boxed")

    def resolve_boundary(self, text: str, *, eos: bool) -> AnswerResolution:
        # A complete \boxed{...} is self-delimiting regardless of EOS.
        del eos
        return self.resolve_reasoning(text)

    def resolve_final(self, text: str) -> AnswerResolution:
        stripped = text.strip()
        if not stripped:
            return AnswerResolution(False, "empty", text)
        boxed = _last_complete_boxed(stripped)
        if boxed is not None:
            return self._resolve(text, boxed, "final_boxed")
        cleaned = _FINAL_PREFIX.sub("", stripped).strip()
        if "\n\n" in cleaned:
            cleaned = cleaned.split("\n\n", 1)[0].strip()
        return self._resolve(text, cleaned, "final_expression")
