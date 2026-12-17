"""Checks at the boundary between a registered batch and its initial forecast."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from time import perf_counter
from typing import Any

from vbl import Lifecycle
from vbl.control import PolicyContext
from vbl.errors import CapabilityError, ValidationError
from vbl.models import LAST_HIDDEN, FeatureRequest

from ..preparation import AllocationProposal, DeferredFixed, PolicyBatch, PreparedPolicy, fixed_plan

# Persisted with each method in the experiment manifest, separately from training metadata.
INITIAL_SOURCE = {"provider": "vllm_v1", "boundary": "prompt_end", "feature": LAST_HIDDEN}


def initial_options(cfg, meta, model_sha):
    if cfg["model"]["backend"] != "vllm" or os.getenv("VLLM_USE_V2_MODEL_RUNNER") != "0":
        raise CapabilityError(
            "initial observation requires patched vLLM with VLLM_USE_V2_MODEL_RUNNER=0"
        )
    if meta.get("model_sha256") != model_sha:
        raise ValueError("initial predictor requires a matching model fingerprint")
    return {"model_sha256": model_sha}


def validate_batch(batch: PolicyBatch, cap: int, minimum: int = 1) -> None:
    if not batch.members or len(batch.caps) != len(batch.members):
        raise ValidationError("empty batch or duplicate query")
    if any(not m.prompt_ids or not minimum <= m.hard_cap <= cap for m in batch.members):
        raise ValidationError("missing prompt or hard cap outside trained coverage")


def initial_rows(batch: PolicyBatch, context: PolicyContext) -> tuple[FeatureRequest, ...]:
    queries = context.snapshot.queries
    if tuple(queries) != tuple(batch.caps) or any(
        q.lifecycle is not Lifecycle.OPEN
        or q.has_received_credit
        or q.in_flight
        or q.consumed
        or q.hard_cap != m.hard_cap
        for q, m in zip(queries.values(), batch.members, strict=True)
    ):
        raise ValidationError("initial prediction requires the original, fresh query batch")
    return tuple(FeatureRequest(k, 0) for k in queries)


def prompt_states(batch: PolicyBatch, context: PolicyContext) -> Any:
    features = context.features
    if (
        features is None
        or features.rows != initial_rows(batch, context)
        or features.positions != tuple(len(m.prompt_ids) - 1 for m in batch.members)
    ):
        raise ValidationError("missing or misaligned initial prompt observations")
    return features.values


def host_states(states: Any, rows: int, width: int) -> Any:
    import torch

    if (
        not isinstance(states, torch.Tensor)
        or states.shape != (rows, width)
        or states.dtype != torch.bfloat16
    ):
        raise ValueError("expected one BF16 hidden state per prompt at the trained width")
    return states.detach().cpu()


def observed_fixed(
    batch: PolicyBatch,
    method_id: str,
    forecast: Callable[[Any, list[int]], list[tuple[float, ...]]],
    solve: Callable[[list[tuple[float, ...]]], Mapping[str, int]],
) -> PreparedPolicy:
    """Report the initial observation separately from a committed one-shot allocation."""
    if batch.budget == 0:
        return fixed_plan(batch, dict.fromkeys(batch.caps, 0), method_id)

    def propose(context: PolicyContext) -> AllocationProposal:
        start = perf_counter()
        curves = forecast(prompt_states(batch, context), list(batch.caps.values()))
        predicted = perf_counter()
        amounts = solve(curves)
        return AllocationProposal(
            amounts,
            dict(
                prediction_calls=1,
                prediction_seconds=predicted - start,
                solve_seconds=perf_counter() - predicted,
                positions={m.query_id: len(m.prompt_ids) - 1 for m in batch.members},
                curves=dict(zip(batch.caps, curves, strict=True)),
                planned=amounts,
            ),
        )

    return PreparedPolicy(DeferredFixed(propose), method_id)
