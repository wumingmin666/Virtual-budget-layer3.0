from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from vbl.errors import CapabilityError, CapacityError, ConflictError, NoProgress
from vbl.models import GenerationRequest, ModelAdapter
from vbl.models.features import FeatureBatch, FeatureRequest, FeatureSpec
from vbl.types import Blocker, Lifecycle, Reason

from .base import BackendCapabilities, FeatureUsage, Gate, GenerationResult
from .vllm_features import observation_support
from .vllm_hooks import ExecutionTrace


def termination_options(eos_ids, ignore_eos: bool) -> dict[str, Any]:
    """vLLM normally adds the tokenizer EOS and generation defaults.

    Disable implicit stops and pass exactly the adapter's resolved set. In the
    pinned vLLM release explicit stop IDs remain active with ignore_eos=True.
    """
    return {"ignore_eos": True, "stop_token_ids": [] if ignore_eos else sorted(eos_ids)}


def observation_candidate(width: int | None) -> FeatureSpec | None:
    """Configuration only. Actual support requires an initialized runner."""
    if width is None or os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "0":
        return None
    return FeatureSpec(width)


class VLLMBackend:
    def __init__(
        self,
        model: str,
        *,
        resident_capacity: int = 32,
        max_model_len: int | None = None,
        gpu_memory_utilization: float = 0.45,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ):
        self.model = model
        self.model_adapter = (
            ModelAdapter(model, max_model_len, chat_template_kwargs=chat_template_kwargs)
            if chat_template_kwargs is not None
            else ModelAdapter(model, max_model_len)
        )
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.feature_candidate = observation_candidate(self.model_adapter.metadata.hidden_size)
        self._constraints: set[str] = set()
        self._prefer_decode = False
        self._failed = False
        self.capabilities = BackendCapabilities(
            observation_unavailable="vLLM engine has not been initialized",
            resident_capacity=resident_capacity,
            sampling=("greedy", "temperature_top_p"),
            structured_outputs=("regex", "choice", "json", "grammar"),
        )
        self._engine: Any = None
        self._gate: Gate | None = None
        self._states: dict[str, tuple[str, int]] = {}
        self._reserved_blocks = 0

    def _initialize(self, gate: Gate) -> None:
        if self._failed:
            raise CapabilityError("failed engine must be replaced")
        if self._engine is not None:
            if self._gate is not gate:
                raise CapabilityError("an engine instance cannot serve different runtimes")
            return
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        import inspect

        from vllm.engine.arg_utils import EngineArgs
        from vllm.v1.engine.llm_engine import LLMEngine

        if "vbl_gate" not in inspect.signature(LLMEngine.from_engine_args).parameters:
            raise CapabilityError("use the independently patched vLLM 0.31.0 source on PYTHONPATH")
        self.context_window = self.model_adapter.context_window
        self.max_model_len = self.context_window.effective_limit
        args = EngineArgs(
            model=self.model,
            dtype="bfloat16",
            max_model_len=self.max_model_len,
            max_num_seqs=self.capabilities.resident_capacity,
            max_num_batched_tokens=4096,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enforce_eager=True,
            enable_prefix_caching=False,
            async_scheduling=False,
            disable_log_stats=True,
        )
        engine_type: Any = LLMEngine
        self._engine = engine_type.from_engine_args(
            args, enable_multiprocessing=False, vbl_gate=gate
        )
        self._gate = gate
        scheduler = self._engine.engine_core.engine_core.scheduler
        self._scheduler = scheduler
        self._hooks = scheduler.vbl_hooks
        from vllm.v1.core.sched.output import SchedulerOutput
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        groups = scheduler.kv_cache_manager.kv_cache_config.kv_cache_groups
        if len(groups) != 1 or not isinstance(groups[0].kv_cache_spec, FullAttentionSpec):
            self.shutdown()
            raise CapabilityError(
                "v0.3 admission currently supports single-group full-attention KV"
            )
        try:
            features, reason = observation_support(
                self.feature_candidate, self._engine.engine_core.engine_core, SchedulerOutput
            )
        except Exception:
            self.shutdown()
            raise
        self.capabilities = replace(
            self.capabilities,
            model_features=features,
            sample_recovery=bool(features),
            observation_unavailable=reason,
        )
        self._block_size = scheduler.block_size
        self._block_capacity = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()

    def submit(self, query_id: str, request: object, gate: Gate) -> None:
        if not isinstance(request, GenerationRequest):
            raise TypeError("GenerationRequest required")
        cap = gate.query_snapshot(query_id).hard_cap
        prompt_ids = self.model_adapter.prepare(request, cap, self.capabilities.structured_outputs)
        needed = len(prompt_ids) + cap
        self._initialize(gate)
        blocks = (needed + self._block_size - 1) // self._block_size
        if (
            len(self._states) >= self.capabilities.resident_capacity
            or self._reserved_blocks + blocks > self._block_capacity
        ):
            raise CapacityError(
                "resident slots or conservative full-trajectory KV admission exceeded"
            )
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        structured = None
        if request.output_constraint is not None:
            constraint = request.output_constraint
            if constraint.kind == "regex":
                assert isinstance(constraint.value, str)
                structured = StructuredOutputsParams(regex=constraint.value)
            elif constraint.kind == "choice":
                assert isinstance(constraint.value, tuple)
                structured = StructuredOutputsParams(choice=list(constraint.value))
            elif constraint.kind == "json":
                assert isinstance(constraint.value, (str, dict))
                structured = StructuredOutputsParams(json=constraint.value)
            else:
                assert constraint.kind == "grammar"
                assert isinstance(constraint.value, str)
                structured = StructuredOutputsParams(grammar=constraint.value)

        params = SamplingParams(
            n=1,
            temperature=request.temperature,
            top_p=request.top_p,
            seed=request.seed,
            max_tokens=cap,
            **termination_options(self.model_adapter.eos_ids, request.ignore_eos),
            structured_outputs=structured,
        )
        rid = self._engine.add_request(
            query_id, {"prompt_token_ids": prompt_ids}, params, vbl_query_id=query_id
        )
        if structured is not None:
            self._constraints.add(rid)
        self._states[query_id] = (rid, blocks)
        self._reserved_blocks += blocks

    def _abort_failed_step(self) -> None:
        self._failed = True
        self._hooks.fail_unaccepted()
        assert self._gate is not None
        for qid in self._states:
            self._gate.finish(qid, Reason.ERROR)

    def observe(self, rows: tuple[FeatureRequest, ...]) -> FeatureBatch:
        if not self.capabilities.sample_recovery or self._failed:
            raise CapabilityError("observation requires patched local single-GPU V1 worker")
        hooks = self._hooks
        ids = [self._states[r.query_id][0] for r in rows]
        if self._constraints.intersection(ids):
            raise CapabilityError("observation of structured sampling is unsupported")
        hits = sum(rid in hooks.ready for rid in ids)
        for rid in ids:
            if rid in hooks.ready:
                hooks.traces[hooks.ready[rid].query_id].hits += 1
        start = hooks.observed_inputs
        try:
            while missing := set(ids).difference(hooks.ready):
                for rid in missing:
                    req = self._scheduler.requests[rid]
                    q = hooks.gate.query_snapshot(req.vbl_query_id)
                    if q.lifecycle is not Lifecycle.OPEN or Blocker.POLICY_HOLD in q.blockers:
                        raise ConflictError("target no longer observable")
                    if (
                        req.num_output_tokens != q.consumed
                        or req.num_computed_tokens >= req.num_tokens
                    ):
                        raise RuntimeError("worker prefix unavailable")
                hooks.observing = missing
                before = hooks.observed_inputs
                self._engine.step()
                if hooks.observed_inputs <= before:
                    raise NoProgress("vLLM observation did not advance")
            return hooks.view(
                rows,
                ids,
                self.capabilities.model_features[0],
                hits,
                hooks.observed_inputs - start,
            )
        except ConflictError:
            raise
        except BaseException:
            self._abort_failed_step()
            raise
        finally:
            hooks.observing = set()

    def step(self) -> set[str]:
        try:
            assert self._gate is not None
            if self._hooks.ready:
                ordinary = any(
                    rid not in self._hooks.ready and self._gate.is_eligible(qid)
                    for qid, (rid, _) in self._states.items()
                )
                self._hooks.select_samples(self._prefer_decode, ordinary)
                self._prefer_decode = bool(self._hooks.sampling)
            outputs = self._engine.step()
        except BaseException:
            self._abort_failed_step()
            raise
        finally:
            self._hooks.sampling.clear()
        changed_ids = {output.request_id for output in outputs}
        return {
            qid
            for qid, (rid, _) in self._states.items()
            if qid in changed_ids or rid in changed_ids
        }

    def cancel(self, query_id: str) -> None:
        state = self._states.get(query_id)
        if not self._failed and state is not None and state[0] in self._scheduler.requests:
            self._engine.abort_request([state[0]], internal=True)

    def result(self, query_id: str) -> GenerationResult:
        trace = self._hooks.traces.get(query_id)
        if trace is None:
            trace = ExecutionTrace()
        assert self._gate is not None
        return GenerationResult(
            query_id,
            tuple(trace.output),
            self._gate.query_snapshot(query_id).terminal_reason,
            trace.prefill_count,
            max(0, trace.prompt_computed - trace.prompt_length),
            trace.preemptions,
            ",".join(str(i) for i in sorted(trace.identities)),
            FeatureUsage(
                trace.observed_prefill,
                trace.observed_boundary,
                trace.hits,
                trace.recovered,
                int(self._states[query_id][0] in self._hooks.ready),
            ),
        )

    def release(self, query_id: str) -> None:
        state = self._states.pop(query_id, None)
        if state is not None:
            self._hooks.ready.pop(state[0], None)
            self._constraints.discard(state[0])
            self._reserved_blocks -= state[1]
            self._hooks.traces.pop(query_id, None)

    def drain_releases(self) -> None:
        if self._failed and not self._states:
            self.shutdown()
        elif self._engine is not None and not self._states and self._scheduler.finished_req_ids:
            # One cleanup-only iteration: no requests remain and no output is generated.
            self._engine.step()

    def shutdown(self) -> None:
        for qid in tuple(self._states):
            self.cancel(qid)
            self.release(qid)
        if self._engine is not None:
            self._engine.engine_core.shutdown()
            self.capabilities = replace(
                self.capabilities,
                model_features=(),
                sample_recovery=False,
                observation_unavailable="vLLM engine has been shut down",
            )
            self._engine = None
            self._scheduler = None
            self._gate = None
            self._failed = self._prefer_decode = False
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
