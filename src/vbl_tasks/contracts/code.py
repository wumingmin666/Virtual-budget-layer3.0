"""Versioned Python code answer contracts using Python standard library only."""

from __future__ import annotations

import ast
import re
import textwrap
import warnings
from dataclasses import dataclass

from ..types import AnswerResolution

_MAX_CODE_LENGTH = 16_000
_PYTHON_FENCE_LANGS = frozenset({"", "python", "python3", "py"})
_FENCE_OPEN = re.compile(r"^[ \t]*```([A-Za-z0-9_+-]*)[ \t]*$")
_FENCE_CLOSE = re.compile(r"^[ \t]*```[ \t]*$")
_CODE_START = re.compile(r"^(?:def |class |import |from |@)")


def normalize_python_code(value: str) -> str | None:
    """Normalize line endings and indentation without altering Python semantics."""
    if not isinstance(value, str):
        return None
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = textwrap.dedent(text).strip()
    if not text or len(text) > _MAX_CODE_LENGTH:
        return None
    return text


def _is_valid_python(code: str) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return bool(tree.body)


def _scan_fences(text: str) -> tuple[list[tuple[str, str]], tuple[str, str] | None]:
    """Return all closed fenced code blocks and an optional trailing unclosed block."""
    closed: list[tuple[str, str]] = []
    in_fence = False
    lang = ""
    buf: list[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not in_fence:
            m = _FENCE_OPEN.match(line)
            if m:
                in_fence = True
                lang = m.group(1).strip().casefold()
                buf = []
        elif _FENCE_CLOSE.match(line):
            closed.append((lang, "\n".join(buf)))
            in_fence = False
            lang = ""
            buf = []
        else:
            buf.append(line)
    unclosed = (lang, "\n".join(buf)) if in_fence else None
    return closed, unclosed


def _last_python_block(blocks: list[tuple[str, str]]) -> str | None:
    for lang, body in reversed(blocks):
        if lang in _PYTHON_FENCE_LANGS:
            return body
    return None


def _extract_bare_python(text: str) -> str | None:
    """Fallback extractor for unfenced Python code after natural completion or finalization."""
    cleaned = normalize_python_code(text)
    if cleaned is None:
        return None
    if _is_valid_python(cleaned):
        return cleaned
    lines = cleaned.split("\n")
    start_idx: int | None = None
    for i, line in enumerate(lines):
        if _CODE_START.match(line):
            start_idx = i
            break
    if start_idx is None:
        return None
    candidate_lines = lines[start_idx:]
    # Trim trailing prose lines from the bottom until valid Python syntax is obtained.
    for end in range(len(candidate_lines), 0, -1):
        chunk = normalize_python_code("\n".join(candidate_lines[:end]))
        if chunk is not None and _is_valid_python(chunk):
            return chunk
    return None


@dataclass(frozen=True)
class CodeAnswerContract:
    name: str = "code_python@1"

    def __post_init__(self) -> None:
        if self.name != "code_python@1":
            raise ValueError("unsupported code contract")

    @property
    def constraint(self) -> tuple[str, str | tuple[str, ...]] | None:
        # Arbitrary Python solutions cannot be constrained by a single regex; use prompt_only.
        return None

    def _resolve(self, raw: str, extracted: str | None, method: str) -> AnswerResolution:
        if extracted is None:
            return AnswerResolution(False, "missing" if raw.strip() else "empty", raw)
        canonical = normalize_python_code(extracted)
        if canonical is None or not _is_valid_python(canonical):
            return AnswerResolution(False, "syntax_error", raw, method)
        return AnswerResolution(
            True, "valid", raw, method, canonical, f"```python\n{canonical}\n```"
        )

    def resolve_reasoning(self, text: str) -> AnswerResolution:
        return self.resolve_boundary(text, eos=True)

    def resolve_boundary(self, text: str, *, eos: bool) -> AnswerResolution:
        if not text.strip():
            return AnswerResolution(False, "empty", text)
        closed, unclosed = _scan_fences(text)
        # If generation was truncated mid-fence before EOS, force finalization rather than
        # trusting partial or superseded code blocks.
        if unclosed is not None and not eos:
            return AnswerResolution(False, "incomplete", text, "unclosed_fence")
        last_closed = _last_python_block(closed)
        if last_closed is not None:
            return self._resolve(text, last_closed, "last_closed_fence")
        if eos:
            if unclosed is not None and unclosed[0] in _PYTHON_FENCE_LANGS:
                return self._resolve(text, unclosed[1], "unclosed_fence_eos")
            bare = _extract_bare_python(text)
            if bare is not None:
                return self._resolve(text, bare, "bare_python_eos")
            return AnswerResolution(False, "missing", text)
        return AnswerResolution(False, "incomplete", text)

    def resolve_final(self, text: str) -> AnswerResolution:
        if not text.strip():
            return AnswerResolution(False, "empty", text)
        # Support prefilled opening fence in finalization instruction (ending with ```python\n),
        # where model output starts directly with code and ends at a closing ``` line.
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        first_fence = next((i for i, ln in enumerate(lines) if _FENCE_OPEN.match(ln)), None)
        if first_fence is not None and first_fence > 0 and _FENCE_CLOSE.match(lines[first_fence]):
            prefix_code = normalize_python_code("\n".join(lines[:first_fence]))
            if prefix_code is not None and _is_valid_python(prefix_code):
                return self._resolve(text, prefix_code, "final_prefilled_fence")
        closed, unclosed = _scan_fences(text)
        last_closed = _last_python_block(closed)
        if last_closed is not None:
            return self._resolve(text, last_closed, "final_closed_fence")
        if unclosed is not None and unclosed[0] in _PYTHON_FENCE_LANGS:
            return self._resolve(text, unclosed[1], "final_unclosed_fence")
        bare = _extract_bare_python(text)
        if bare is not None:
            return self._resolve(text, bare, "final_bare_python")
        return AnswerResolution(False, "syntax_error", text, "final_raw")
