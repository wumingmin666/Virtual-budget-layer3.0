"""Conservative context admission shared by the real backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

_MAX_SANE_CONTEXT = 10_000_000


def _declared_limit(value: Any) -> int | None:
    if type(value) is not int or not 0 < value <= _MAX_SANE_CONTEXT:
        return None
    return value


@dataclass(frozen=True)
class ContextWindow:
    """The one effective context limit and the declarations used to resolve it."""

    effective_limit: int
    source: str
    configured_limit: int | None
    model_limit: int | None
    tokenizer_limit: int | None

    def to_dict(self) -> dict[str, int | str | None]:
        return asdict(self)

    def require_capacity(
        self, prompt_tokens: int, output_tokens: int, *, label: str = "request"
    ) -> None:
        if type(prompt_tokens) is not int or prompt_tokens < 1:
            raise ValueError(f"{label} requires a nonempty tokenized prompt")
        if type(output_tokens) is not int or output_tokens < 0:
            raise ValueError(f"{label} output token cap must be nonnegative")
        if prompt_tokens + output_tokens > self.effective_limit:
            raise ValueError(
                f"{label} exceeds effective context limit: "
                f"{prompt_tokens} prompt + {output_tokens} output > {self.effective_limit}"
            )


def resolve_context_window(
    model_config: Any,
    tokenizer: Any,
    configured_limit: int | None = None,
) -> ContextWindow:
    """Resolve one conservative limit for every component in a model pipeline.

    Explicit configuration is authoritative but may not exceed either sane model
    declaration. Without an explicit value, the minimum sane declaration wins.
    This deliberately rejects ambiguity instead of silently truncating inputs.
    """

    if configured_limit is not None and (type(configured_limit) is not int or configured_limit < 1):
        raise ValueError("configured context limit must be a positive integer")
    model_limit = _declared_limit(getattr(model_config, "max_position_embeddings", None))
    tokenizer_limit = _declared_limit(getattr(tokenizer, "model_max_length", None))
    declarations = [limit for limit in (model_limit, tokenizer_limit) if limit is not None]
    declared_limit = min(declarations) if declarations else None
    if configured_limit is not None:
        if declared_limit is not None and configured_limit > declared_limit:
            raise ValueError(
                "configured context limit exceeds a model/tokenizer declaration: "
                f"{configured_limit} > {declared_limit}"
            )
        effective = configured_limit
        source = "configured"
    elif declared_limit is not None:
        effective = declared_limit
        if model_limit is not None and tokenizer_limit is not None:
            source = "minimum_model_tokenizer_declaration"
        elif model_limit is not None:
            source = "model_config"
        else:
            source = "tokenizer"
    else:
        raise ValueError("model and tokenizer do not declare a usable context limit")
    return ContextWindow(
        effective,
        source,
        configured_limit,
        model_limit,
        tokenizer_limit,
    )
