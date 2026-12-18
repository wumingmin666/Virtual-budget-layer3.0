from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from vbl.errors import CapacityError
from vbl.models import GenerationRequest, ModelAdapter
from vbl.types import Observation, Permit, Reason

from .base import BackendCapabilities, Gate, GenerationResult


@dataclass
class _State:
    request: GenerationRequest
    gate: Gate
    input_ids: Any
    generator: Any
    reserved_tokens: int
    output: list[int] = field(default_factory=list)
    cache: Any = None
    prefill_count: int = 0
    prompt_tokens_computed: int = 0


def kv_bytes_per_token(config: Any, item_size: int) -> int:
    """Conservative dense attention estimate. Other layouts need an explicit capacity."""
    from vbl.errors import CapabilityError
    from vbl.models.metadata import hidden_width, text_config

    text = text_config(config)
    layers = getattr(text, "num_hidden_layers", None)
    heads = getattr(text, "num_attention_heads", None)
    kv_heads = getattr(text, "num_key_value_heads", None)
    if kv_heads is None:
        kv_heads = heads
    dim = getattr(text, "head_dim", None)
    if dim is None:
        width = hidden_width(config)
        if width and type(heads) is int and heads > 0 and width % heads == 0:
            dim = width // heads
    if (
        any(type(v) is not int or v < 1 for v in (layers, kv_heads, dim, item_size))
        or getattr(text, "kv_lora_rank", None) is not None
        or any(
            t not in ("full_attention", "sliding_attention")
            for t in (getattr(text, "layer_types", None) or ())
        )
    ):
        raise CapabilityError("unknown KV layout, provide kv_capacity_tokens")
    assert layers is not None and kv_heads is not None and dim is not None
    return 2 * layers * kv_heads * dim * item_size


class TransformersBackend:
    """One persistent causal-LM cache and RNG per query, with conservative KV admission."""

    def __init__(
        self,
        model: str,
        *,
        device: str = "cuda",
        dtype: str = "bfloat16",
        resident_capacity: int = 32,
        kv_capacity_tokens: int | None = None,
        max_model_len: int | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.device = device
        self.model_adapter = (
            ModelAdapter(model, max_model_len, chat_template_kwargs=chat_template_kwargs)
            if chat_template_kwargs is not None
            else ModelAdapter(model, max_model_len)
        )
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model,
            dtype=getattr(torch, dtype),
            local_files_only=True,
            attn_implementation="sdpa",
        )
        move_to_device: Any = self.model.to
        self.model = move_to_device(device).eval()
        config = self.model.config
        self.context_window = self.model_adapter.context_window
        self.model_limit = self.context_window.effective_limit
        if kv_capacity_tokens is None:
            if device.startswith("cuda"):
                size = kv_bytes_per_token(config, next(self.model.parameters()).element_size())
                free, _ = torch.cuda.mem_get_info(device)
                kv_capacity_tokens = int(free * 0.5) // size
            else:
                kv_capacity_tokens = resident_capacity * self.model_limit
        if type(kv_capacity_tokens) is not int or kv_capacity_tokens < 1:
            raise ValueError("expected a positive KV token capacity")
        self.kv_capacity_tokens = kv_capacity_tokens
        self._reserved_tokens = 0
        self.capabilities = BackendCapabilities(
            resident_capacity=resident_capacity, sampling=("greedy", "temperature_top_p")
        )
        self.eos_ids = self.model_adapter.eos_ids
        self._states: dict[str, _State] = {}

    def submit(self, query_id: str, request: object, gate: Gate) -> None:
        if not isinstance(request, GenerationRequest):
            raise TypeError("GenerationRequest required")
        cap = gate.query_snapshot(query_id).hard_cap
        tokens = self.model_adapter.prepare(request, cap, self.capabilities.structured_outputs)
        ids = self.torch.tensor([tokens], dtype=self.torch.long)
        required = ids.shape[1] + cap
        if (
            len(self._states) >= self.capabilities.resident_capacity
            or self._reserved_tokens + required > self.kv_capacity_tokens
        ):
            raise CapacityError(
                "resident slots, model context or conservative KV capacity exceeded"
            )
        generator = self.torch.Generator(device=self.device).manual_seed(request.seed)
        self._states[query_id] = _State(request, gate, ids.to(self.device), generator, required)
        self._reserved_tokens += required

    def step(self) -> set[str]:
        changed = set()
        for qid, state in tuple(self._states.items()):
            permit = state.gate.reserve(qid)
            if not isinstance(permit, Permit):
                continue
            try:
                with self.torch.inference_mode():
                    if state.cache is None:
                        output = self.model(input_ids=state.input_ids, use_cache=True)
                        state.prefill_count += 1
                        state.prompt_tokens_computed += state.input_ids.shape[1]
                    else:
                        last = self.torch.tensor([[state.output[-1]]], device=self.device)
                        output = self.model(
                            input_ids=last, past_key_values=state.cache, use_cache=True
                        )
                    state.cache = output.past_key_values
                    token = self._sample(output.logits[0, -1], state)
            except BaseException:
                state.gate.refund(
                    permit.permit_id, "transformers execution failed before acceptance"
                )
                state.gate.finish(qid, Reason.ERROR)
                raise
            state.output.append(token)
            reason = Reason.EOS if not state.request.ignore_eos and token in self.eos_ids else None
            state.gate.settle(permit.permit_id, 1, Observation((token,)), reason)
            changed.add(qid)
        return changed

    def _sample(self, logits: Any, state: _State) -> int:
        torch = self.torch
        if not state.request.temperature:
            return int(logits.argmax().item())
        probs = torch.softmax(logits.float() / state.request.temperature, dim=-1)
        if state.request.top_p < 1:
            sorted_probs, indices = torch.sort(probs, descending=True)
            remove = sorted_probs.cumsum(-1) - sorted_probs > state.request.top_p
            sorted_probs[remove] = 0
            sorted_probs /= sorted_probs.sum()
            choice = torch.multinomial(sorted_probs, 1, generator=state.generator)
            return int(indices[choice].item())
        return int(torch.multinomial(probs, 1, generator=state.generator).item())

    def cancel(self, query_id: str) -> None:
        # Synchronous steps have already acknowledged every in-flight token at this boundary.
        return None

    def result(self, query_id: str) -> GenerationResult:
        state = self._states[query_id]
        return GenerationResult(
            query_id,
            tuple(state.output),
            state.gate.query_snapshot(query_id).terminal_reason,
            state.prefill_count,
            max(0, state.prompt_tokens_computed - state.input_ids.shape[1]),
            request_identity=str(id(state)),
        )

    def release(self, query_id: str) -> None:
        state = self._states.pop(query_id, None)
        if state:
            self._reserved_tokens -= state.reserved_tokens
            state.cache = None

    def shutdown(self) -> None:
        for qid in tuple(self._states):
            self.release(qid)
        self.model = None
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()
