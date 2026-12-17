from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from vbl.errors import CapacityError
from vbl.types import Lifecycle, Observation, Permit, Reason

from .base import BackendCapabilities, Gate, GenerationResult


@dataclass(frozen=True)
class FakeRequest:
    length: int = 32
    token_ids: tuple[int, ...] | None = None
    eos_token_id: int | None = None
    fail_at: int | None = None
    delay_seconds: float = 0

    def __post_init__(self) -> None:
        if (
            type(self.length) is not int
            or self.length < 0
            or not math.isfinite(self.delay_seconds)
            or self.delay_seconds < 0
        ):
            raise ValueError("invalid fake length or delay")
        if self.token_ids is not None:
            object.__setattr__(self, "token_ids", tuple(self.token_ids))
            if any(type(t) is not int or t < 0 for t in self.token_ids):
                raise ValueError("invalid token ids")


@dataclass
class State:
    request: FakeRequest
    gate: Gate
    output: list[int] = field(default_factory=list)
    prefill_count: int = 0


class FakeBackend:
    def __init__(self, capacity: int = 2048):
        self.capabilities = BackendCapabilities(resident_capacity=capacity)
        self._states: dict[str, State] = {}
        self.step_calls = 0

    def submit(self, query_id: str, request: object, gate: Gate) -> None:
        if not isinstance(request, FakeRequest) or request.length < 0:
            raise ValueError("FakeRequest with non-negative length required")
        if len(self._states) >= self.capabilities.resident_capacity:
            raise CapacityError("fake resident capacity exceeded")
        self._states[query_id] = State(request, gate)
        if request.token_ids == () or (request.token_ids is None and not request.length):
            gate.finish(query_id, Reason.EOS)

    def step(self) -> set[str]:
        self.step_calls += 1
        changed = set()
        for qid, state in tuple(self._states.items()):
            permit = state.gate.reserve(qid)
            if not isinstance(permit, Permit):
                continue
            if not state.prefill_count:
                state.prefill_count = 1
            index = len(state.output)
            if state.request.delay_seconds:
                time.sleep(state.request.delay_seconds)
            if state.request.fail_at == index:
                state.gate.refund(permit.permit_id, "injected failure before token")
                state.gate.finish(qid, Reason.ERROR)
                changed.add(qid)
                continue
            token = (
                state.request.token_ids[index]
                if state.request.token_ids is not None
                else index + 100
            )
            length = (
                len(state.request.token_ids)
                if state.request.token_ids is not None
                else state.request.length
            )
            reason = (
                Reason.EOS if index + 1 == length or token == state.request.eos_token_id else None
            )
            state.output.append(token)
            state.gate.settle(permit.permit_id, 1, Observation((token,)), reason)
            changed.add(qid)
        return changed

    def cancel(self, query_id: str) -> None:
        state = self._states.get(query_id)
        if state and state.gate.query_snapshot(query_id).lifecycle is Lifecycle.OPEN:
            state.gate.finish(query_id, Reason.CANCELLED)

    def result(self, query_id: str) -> GenerationResult:
        state = self._states[query_id]
        return GenerationResult(
            query_id,
            tuple(state.output),
            state.gate.query_snapshot(query_id).terminal_reason,
            state.prefill_count,
            request_identity=str(id(state)),
        )

    def release(self, query_id: str) -> None:
        self._states.pop(query_id, None)

    def shutdown(self) -> None:
        self._states.clear()
