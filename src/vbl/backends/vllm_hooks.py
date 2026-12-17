"""Narrow engine hooks: permit ownership and diagnostics, NEVER a second ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vbl.errors import CapabilityError, CapacityError
from vbl.types import Lifecycle, Observation, Permit, Reason

from .base import Gate
from .vllm_features import Boundaries


@dataclass
class ExecutionTrace:
    output: list[int] = field(default_factory=list)
    identities: set[int] = field(default_factory=set)
    prefill_count: int = 0
    prompt_computed: int = 0
    prompt_length: int = 0
    preemptions: int = 0
    computed: int = 0
    observed_prefill: int = 0
    observed_boundary: int = 0
    hits: int = 0
    recovered: int = 0


class SchedulerHooks(Boundaries):
    def __init__(self, gate: Gate, config: Any):
        if (
            config.scheduler_config.async_scheduling
            or config.speculative_config is not None
            or config.kv_transfer_config is not None
            or config.parallel_config.pipeline_parallel_size != 1
        ):
            raise CapabilityError(
                "VBL requires synchronous, non-speculative, single-process local KV"
            )
        super().__init__()
        self.gate = gate
        self.permits: dict[str, Permit] = {}
        self.traces: dict[str, ExecutionTrace] = {}
        self.pending_compute: dict[str, tuple[int, int]] = {}

    def select_samples(self, prefer_decode: bool, ordinary: bool) -> None:
        """Reserve once, before projection. A blocked row retains its saved vector."""
        if prefer_decode and ordinary:
            return
        for rid, state in self.ready.items():
            qid = state.query_id
            if not self.gate.is_eligible(qid):
                continue
            if state.consumed != self.gate.query_snapshot(qid).consumed:
                raise RuntimeError("stale sample boundary")
            permit = self.gate.reserve(qid)
            if isinstance(permit, Permit):
                self.permits[rid] = permit
                self.sampling[rid] = state.vector

    def eligible(self, request: Any) -> bool:
        rid = request.request_id
        if self.observing:
            return rid in self.observing and rid not in self.ready
        return (
            not self.sampling
            and rid not in self.ready
            and bool(request.vbl_query_id and self.gate.is_eligible(request.vbl_query_id))
        )

    def schedule(self, request: Any, count: int, start: int) -> bool:
        qid = request.vbl_query_id
        if not qid:
            raise CapabilityError("all requests on an attached engine require a VBL query ID")
        if self.observing:
            if not self.eligible(request) or start + count > request.num_tokens:
                raise RuntimeError("observation outside committed prefix")
        elif start + count >= request.num_tokens:
            permit = self.gate.reserve(qid)
            if not isinstance(permit, Permit):
                return False
            if request.request_id in self.permits:
                raise RuntimeError("multiple in-flight outputs for one request")
            self.permits[request.request_id] = permit
        elif not self.eligible(request):
            return False
        trace = self.traces.get(qid)
        if trace is None:
            trace = self.traces[qid] = ExecutionTrace()
        trace.identities.add(id(request))
        trace.prompt_length = request.num_prompt_tokens
        trace.preemptions = max(trace.preemptions, request.num_preemptions)
        self.pending_compute[request.request_id] = (start, count)
        return True

    def accept(self, request: Any, token_ids: list[int], stopped: bool) -> None:
        # Count only forward work whose engine output was actually returned, not a lineage label.
        work = self.pending_compute.pop(request.request_id, None)
        if work is not None:
            start, count = work
            trace = self.traces[request.vbl_query_id]
            if trace.computed != start:
                raise RuntimeError("non-contiguous backbone positions")
            trace.computed += count
            if self.observing:
                self.observed_inputs += count
                prompt = min(count, max(0, trace.prompt_length - start))
                trace.observed_prefill += prompt
                trace.observed_boundary += count - prompt
            trace.prefill_count += int(start == 0)
            trace.prompt_computed += min(count, max(request.num_prompt_tokens - start, 0))
        if request.request_id in self.sampling:
            if len(token_ids) != 1:
                raise RuntimeError("sample-only step must return one token")
            self.recoveries += 1
            self.traces[request.vbl_query_id].recovered += 1
            self.ready.pop(request.request_id)
        permit = self.permits.get(request.request_id)
        if token_ids and permit is None:
            raise RuntimeError("engine accepted an output without a permit")
        if permit is not None:
            if len(token_ids) > 1:
                raise RuntimeError("speculative or multi-output execution is not supported")
            reason = self.reason(request) if stopped else None
            self.gate.settle(
                permit.permit_id, len(token_ids), Observation(tuple(token_ids)), reason
            )
            self.permits.pop(request.request_id)
            self.traces[permit.query_id].output.extend(token_ids)

    @staticmethod
    def reason(request: Any) -> Reason:
        name = request.status.name
        if name == "FINISHED_STOPPED":
            return Reason.EOS
        if name == "FINISHED_LENGTH_CAPPED":
            return Reason.HARD_CAP
        if name == "FINISHED_ABORTED":
            return Reason.CANCELLED
        return Reason.ERROR

    def discard(self, request_id: str, reason: str) -> None:
        self.pending_compute.pop(request_id, None)
        permit = self.permits.pop(request_id, None)
        if permit:
            self.gate.refund(permit.permit_id, reason)

    def finish(self, request: Any) -> None:
        self.discard(request.request_id, "engine confirmed no remaining accepted output")
        qid = request.vbl_query_id
        if qid and self.gate.query_snapshot(qid).lifecycle is Lifecycle.OPEN:
            self.gate.finish(qid, self.reason(request))

    def fail_unaccepted(self) -> None:
        for rid in tuple(self.permits):
            self.discard(rid, "synchronous engine failed before output acceptance")
        self.pending_compute.clear()

    @staticmethod
    def capacity_failure() -> None:
        raise CapacityError("resident KV exhausted: eviction/recompute is prohibited")
