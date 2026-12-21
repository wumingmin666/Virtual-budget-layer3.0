"""Explicit prompt rendering policy; VBL Core remains prompt-opaque."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

from ..errors import CapabilityError, CapacityError
from .metadata import ModelMetadata, require_generation
from .request import GenerationRequest

SystemPromptPolicy = Literal["native_default", "explicit", "none", "preformatted"]
SYSTEM_PROMPT_POLICIES = frozenset(
    cast(tuple[str, ...], ("native_default", "explicit", "none", "preformatted"))
)
_RESERVED_CHAT_TEMPLATE_KWARGS = frozenset({"conversation", "tokenize", "add_generation_prompt"})


def validate_chat_template_kwargs(
    kwargs: Mapping[str, Any] | None,
) -> Mapping[str, bool | int | float | str]:
    if kwargs is None:
        return MappingProxyType({})
    if not isinstance(kwargs, Mapping):
        raise ValueError("chat_template_kwargs must be a mapping")
    cleaned: dict[str, bool | int | float | str] = {}
    for key, value in kwargs.items():
        if not isinstance(key, str) or not key.strip() or key in _RESERVED_CHAT_TEMPLATE_KWARGS:
            raise ValueError(f"invalid chat_template_kwargs key: {key!r}")
        if not isinstance(value, (bool, int, float, str)):
            raise ValueError(f"invalid chat_template_kwargs value for {key!r}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"invalid chat_template_kwargs value for {key!r}")
        cleaned[key] = value
    return MappingProxyType(cleaned)


def validate_system_prompt_policy(
    policy: str,
    system_prompt: str | None,
    *,
    use_chat_template: bool,
) -> SystemPromptPolicy:
    if policy not in SYSTEM_PROMPT_POLICIES:
        raise ValueError(f"unknown system prompt policy: {policy}")
    if use_chat_template:
        if policy == "preformatted":
            raise ValueError("preformatted policy requires chat template rendering to be disabled")
        if policy == "explicit" and not (system_prompt and system_prompt.strip()):
            raise ValueError("explicit system prompt policy requires nonempty text")
        if policy != "explicit" and system_prompt is not None:
            raise ValueError("system prompt text is only valid with explicit policy")
    elif policy != "preformatted" or system_prompt is not None:
        raise ValueError("disabled chat template requires preformatted system prompt policy")
    return cast(SystemPromptPolicy, policy)


def chat_messages(
    user_content: str,
    *,
    policy: str,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    validate_system_prompt_policy(policy, system_prompt, use_chat_template=True)
    if not user_content:
        raise ValueError("user prompt must not be empty")
    messages = []
    if policy == "explicit":
        assert system_prompt is not None
        messages.append({"role": "system", "content": system_prompt})
    elif policy == "none":
        # An explicit empty system message suppresses templates such as Qwen's
        # otherwise implicit vendor-provided default system text.
        messages.append({"role": "system", "content": ""})
    messages.append({"role": "user", "content": user_content})
    return messages


def render_prompt(
    tokenizer: Any,
    user_content: str,
    *,
    use_chat_template: bool,
    policy: str,
    system_prompt: str | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> str:
    validate_system_prompt_policy(policy, system_prompt, use_chat_template=use_chat_template)
    extra = validate_chat_template_kwargs(chat_template_kwargs)
    if not use_chat_template:
        if extra:
            raise ValueError("chat_template_kwargs requires chat template rendering to be enabled")
        if not user_content:
            raise ValueError("preformatted prompt must not be empty")
        return user_content
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("model has no chat template; configure a preformatted prompt")
    return str(
        tokenizer.apply_chat_template(
            chat_messages(user_content, policy=policy, system_prompt=system_prompt),
            tokenize=False,
            add_generation_prompt=True,
            **extra,
        )
    )


def _load_local_tokenizer(model: str) -> Any:
    """Load local tokenizer, preserving ByteLevel tokenizer.json on Transformers 5.x."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tok_json = Path(model) / "tokenizer.json"
    if not tok_json.is_file():
        return tokenizer
    try:
        raw = json.loads(tok_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return tokenizer
    declared = raw.get("decoder", {}).get("type") if isinstance(raw, dict) else None
    backend = getattr(tokenizer, "_tokenizer", None)
    actual = type(getattr(backend, "decoder", None)).__name__ if backend is not None else None
    if declared == "ByteLevel" and actual != "ByteLevel":
        return PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    return tokenizer


class ModelAdapter:
    """Shared tokenization, rendering and admission for local causal language models."""

    def __init__(
        self,
        model: str,
        max_model_len: int | None = None,
        *,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ):
        from transformers import AutoConfig, GenerationConfig

        self.model = model
        self.chat_template_kwargs = validate_chat_template_kwargs(chat_template_kwargs)
        self.config = AutoConfig.from_pretrained(model, local_files_only=True)
        require_generation(self.config)
        self.tokenizer = _load_local_tokenizer(model)
        try:
            generation = GenerationConfig.from_pretrained(model, local_files_only=True)
        except OSError:
            generation = None
        self.metadata = ModelMetadata.resolve(
            self.config, self.tokenizer, generation, max_model_len
        )
        self.context_window = self.metadata.context
        self.eos_ids = self.metadata.eos_token_ids

    def render(
        self, user_content: str, *, policy: str = "native_default", system_prompt: str | None = None
    ) -> str:
        return render_prompt(
            self.tokenizer,
            user_content,
            use_chat_template=policy != "preformatted",
            policy=policy,
            system_prompt=system_prompt,
            chat_template_kwargs=getattr(self, "chat_template_kwargs", None),
        )

    def decode(self, token_ids: tuple[int, ...], *, preserve: tuple[str, ...] = ()) -> str:
        """Retain configured delimiters even when the tokenizer marks them special."""
        if preserve:
            special = set(self.tokenizer.all_special_ids)
            keep = {
                self.tokenizer.convert_tokens_to_ids(t)
                for t in preserve
                if t in self.tokenizer.all_special_tokens
            }
            if keep:
                ids = [i for i in token_ids if i not in special or i in keep]
                return str(self.tokenizer.decode(ids, skip_special_tokens=False))
        return str(self.tokenizer.decode(list(token_ids), skip_special_tokens=True))

    def prepare(
        self, request: GenerationRequest, hard_cap: int, supported: tuple[str, ...]
    ) -> list[int]:
        if request.output_constraint and request.output_constraint.kind not in supported:
            raise CapabilityError(
                f"unsupported structured output: {request.output_constraint.kind}"
            )
        ids = (
            list(request.prompt_token_ids)
            if request.prompt_token_ids is not None
            else list(self.tokenizer.encode(request.prompt, add_special_tokens=False))
        )
        if any(token >= self.metadata.vocab_size for token in ids):
            raise ValueError("input token outside model vocabulary")
        try:
            self.context_window.require_capacity(len(ids), hard_cap)
        except ValueError as exc:
            raise CapacityError(str(exc)) from exc
        return ids
