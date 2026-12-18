"""Single-process handoff between the vLLM worker, scheduler and observer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vbl.errors import CapabilityError
from vbl.models.features import FeatureBatch, FeatureRequest, FeatureSpec


def observation_support(
    candidate: FeatureSpec | None,
    core: Any,
    output_type: Any,
) -> tuple[tuple[FeatureSpec, ...], str | None]:
    """Inspect the existing worker only. No model load, dummy forward or token sampling."""
    if candidate is None:
        return (), "need decoder width and VLLM_USE_V2_MODEL_RUNNER=0"
    if not all(hasattr(output_type, key) for key in ("vbl_observe", "vbl_samples")):
        return (), "missing vLLM observation or recovery patch"
    scheduler = core.scheduler
    if scheduler.use_v2_model_runner or scheduler.parallel_config.world_size != 1:
        return (), "observation requires a single local V1 worker"
    driver = getattr(core.model_executor, "driver_worker", None)
    runner = getattr(getattr(driver, "worker", None), "model_runner", None)
    if runner is None or not callable(getattr(runner, "get_supported_tasks", None)):
        return (), "local model runner is unavailable"
    if "generate" not in runner.get_supported_tasks() or not callable(
        getattr(getattr(runner, "model", None), "compute_logits", None)
    ):
        return (), "model does not support recovery through compute_logits"
    if str(getattr(runner, "dtype", None)).removeprefix("torch.") != candidate.dtype:
        return (), "worker precision disagrees with feature protocol"
    get_width = getattr(getattr(runner, "model_config", None), "get_hidden_size", None)
    if not callable(get_width):
        return (), "worker cannot confirm decoder width"
    width = get_width()
    if width != candidate.width:
        return (), f"worker width {width} differs from configured width {candidate.width}"
    return (candidate,), None


@dataclass(frozen=True)
class Boundary:
    request_id: str
    query_id: str
    consumed: int
    end: int
    vector: Any


class Boundaries:
    """Internal request IDs include the vLLM registration suffix. Never key by batch row."""

    def __init__(self) -> None:
        self.ready: dict[str, Boundary] = {}
        self.observing: set[str] = set()
        self.sampling: dict[str, Any] = {}
        self.observed_inputs = 0
        self.observed_chunks = 0
        self.recoveries = 0

    def confirm(self, request: Any, end: int, vector: Any) -> None:
        rid = request.request_id
        if (
            rid not in self.observing
            or request.num_computed_tokens != end
            or request.num_in_flight_tokens
            or end > request.num_tokens
            or (vector is not None and end != request.num_prompt_tokens + request.num_output_tokens)
            or (vector is None) != (end < request.num_tokens)
        ):
            raise RuntimeError("invalid observed prefix")
        self.observed_chunks += 1
        if vector is not None:
            self.ready[rid] = Boundary(
                rid, request.vbl_query_id, request.num_output_tokens, end, vector
            )

    def view(
        self,
        rows: tuple[FeatureRequest, ...],
        ids: list[str],
        spec: FeatureSpec,
        hits: int,
        inputs: int,
    ) -> FeatureBatch:
        import torch

        states = [self.ready[rid] for rid in ids]
        for rid, r, state in zip(ids, rows, states, strict=True):
            if state.request_id != rid:
                raise RuntimeError("observed row identity mismatch")
            if (r.query_id, r.expected_consumed) != (state.query_id, state.consumed):
                raise RuntimeError("stale observed prefix")
        # stack allocates independent storage even for a single row.
        for state in states:
            vector = state.vector
            if (
                not isinstance(vector, torch.Tensor)
                or vector.shape != (spec.width,)
                or vector.dtype != torch.bfloat16
            ):
                raise CapabilityError(f"expected {spec.dtype} observation of width {spec.width}")
        values = torch.stack([state.vector for state in states])
        if not torch.isfinite(values).all():
            raise RuntimeError("nonfinite observed hidden state")
        return FeatureBatch(
            rows, tuple(s.end - 1 for s in states), values, hits=hits, input_tokens=inputs
        )
