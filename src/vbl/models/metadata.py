"""Resolve text decoder metadata without importing inference or training libraries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from ..errors import CapabilityError
from .context import ContextWindow, resolve_context_window
from .features import FeatureSpec


def _object(value: Any) -> Any:
    return SimpleNamespace(**value) if isinstance(value, Mapping) else value


def text_config(config: Any) -> Any:
    """Prefer the library's decoder selection, including its ambiguity checks."""
    config = _object(config)
    select = getattr(config, "get_text_config", None)
    if callable(select):
        return _object(select())
    nested = [
        getattr(config, key, None)
        for key in ("text_config", "language_config", "llm_config", "decoder")
    ]
    candidates = [v for v in nested if isinstance(v, Mapping) or hasattr(v, "__dict__")]
    if len(candidates) > 1:
        raise ValueError("ambiguous text decoder configuration")
    return _object(candidates[0]) if candidates else config


def _positive(config: Any, *keys: str) -> int | None:
    for key in keys:
        value = getattr(config, key, None)
        if value is not None:
            if type(value) is not int or value <= 0:
                raise ValueError(f"invalid model field {key}")
            return value
    return None


def require_generation(config: Any) -> tuple[str, ...]:
    """Reject incompatible tasks early. An unknown decoder still needs engine validation."""
    config = _object(config)
    names = getattr(config, "architectures", None) or ()
    if not isinstance(names, (list, tuple)) or any(not isinstance(a, str) for a in names):
        raise ValueError("invalid model architectures")
    excluded = (
        "RewardModel",
        "ForSequenceClassification",
        "ForTokenClassification",
        "ForQuestionAnswering",
        "ForMaskedLM",
        "ForMultipleChoice",
        "ForEmbedding",
    )
    if getattr(config, "is_encoder_decoder", False) or (
        names and all(a.endswith(excluded) for a in names)
    ):
        raise CapabilityError(f"expected a causal language generator, got {names}")
    return tuple(names)


def hidden_width(config: Any) -> int | None:
    return _positive(text_config(config), "hidden_size", "n_embd", "d_model")


def hidden_spec(config: Any) -> FeatureSpec:
    width = hidden_width(config)
    if width is None:
        raise CapabilityError("decoder does not declare a hidden feature width")
    return FeatureSpec(width)


@dataclass(frozen=True)
class ModelMetadata:
    model_type: str | None
    architectures: tuple[str, ...]
    hidden_size: int | None
    vocab_size: int
    eos_token_ids: frozenset[int]
    context: ContextWindow
    declared_dtype: str | None

    @classmethod
    def resolve(
        cls, config: Any, tokenizer: Any, generation: Any = None, max_model_len: int | None = None
    ) -> ModelMetadata:
        config = _object(config)
        names = require_generation(config)
        decoder = text_config(config)
        vocab = _positive(decoder, "vocab_size") or _positive(config, "vocab_size")
        if vocab is None:
            raise ValueError("missing text decoder vocab_size")
        eos = None
        for source in (generation, decoder, config, tokenizer):
            eos = getattr(_object(source), "eos_token_id", None)
            if eos is not None:
                break
        values = eos if isinstance(eos, (list, tuple)) else (() if eos is None else (eos,))
        if any(type(i) is not int or i < 0 or i >= vocab for i in values):
            raise ValueError("invalid EOS token for text vocabulary")
        limit = _positive(decoder, "max_position_embeddings", "n_positions", "max_sequence_length")
        if limit is None:
            limit = _positive(
                config, "max_position_embeddings", "n_positions", "max_sequence_length"
            )
        window = resolve_context_window(
            SimpleNamespace(max_position_embeddings=limit), tokenizer, max_model_len
        )
        dtype = getattr(decoder, "dtype", None)
        if dtype is None:
            dtype = getattr(decoder, "__dict__", {}).get("torch_dtype")
        return cls(
            getattr(decoder, "model_type", None) or getattr(config, "model_type", None),
            names,
            hidden_width(config),
            vocab,
            frozenset(values),
            window,
            None if dtype is None else str(dtype).removeprefix("torch."),
        )
