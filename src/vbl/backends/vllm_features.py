"""Single-process handoff between the vLLM worker, scheduler and observer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vbl.errors import CapabilityError
from vbl.models.features import FeatureBatch, FeatureRequest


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
            or (vector is None) != (end < request.num_tokens)
        ):
            raise RuntimeError("invalid observed prefix")
        self.observed_chunks += 1
        if vector is not None:
            self.ready[rid] = Boundary(
                rid, request.vbl_query_id, request.num_output_tokens, end, vector
            )

    def view(
        self, rows: tuple[FeatureRequest, ...], ids: list[str], width: int, hits: int, inputs: int
    ) -> FeatureBatch:
        import torch

        states = [self.ready[rid] for rid in ids]
        for rid, r, state in zip(ids, rows, states, strict=True):
            if state.request_id != rid:
                raise RuntimeError("observed row identity mismatch")
            if (r.query_id, r.expected_consumed) != (state.query_id, state.consumed):
                raise RuntimeError("stale observed prefix")
        # stack allocates independent storage even for a single row.
        values = torch.stack([state.vector for state in states])
        if values.shape != (len(rows), width) or values.dtype != torch.bfloat16:
            raise CapabilityError("unexpected feature shape or precision")
        if not torch.isfinite(values).all():
            raise RuntimeError("nonfinite observed hidden state")
        return FeatureBatch(
            rows, tuple(s.end - 1 for s in states), values, hits=hits, input_tokens=inputs
        )
