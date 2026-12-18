"""Execute one already validated batch on an externally owned Runtime."""

from __future__ import annotations

import time
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from vbl import Event, Lifecycle, PlanStatus, PoolSpec, QuerySpec, VBLRuntime
from vbl.control import Runner, RunState
from vbl.errors import NoProgress
from vbl.models import FeatureRequirement
from vbl.observation import JsonlRecorder
from vbl_policies import PreparedPolicy

from .model_io import ModelIO
from .results import StageResult, StageRun


@dataclass(frozen=True)
class Submission:
    ids: tuple[int, ...]
    request: object
    cap: int


def query_ids(batch_id: str, stage: str, ids: tuple[str, ...]) -> dict[str, str]:
    return {sid: f"{batch_id}-{stage}-{i}" for i, sid in enumerate(ids)}


@dataclass
class Activity:
    first: int = 0
    count: int = 0
    total: int = 0
    recycled: int = 0
    waits: int = 0


@dataclass(frozen=True)
class StageExecutor:
    runtime: VBLRuntime
    model: ModelIO
    backend_id: str
    event_dir: Path | None
    track_prefixes: bool
    decisions_only: bool = False

    def execute(
        self,
        batch_id: str,
        stage: str,
        requests: Mapping[str, Submission],
        budget: int,
        prepared: PreparedPolicy,
        *,
        requirement: FeatureRequirement | None = None,
    ) -> StageRun:
        if not requests:
            return StageRun(MappingProxyType({}), None, 0)
        pool = f"{batch_id}-{stage}"
        qids = query_ids(batch_id, stage, tuple(requests))
        amounts = prepared.allocations
        activity = {k: Activity() for k in qids.values()}

        policy_stats: dict[str, float] = {
            "prediction_calls": prepared.prediction_calls,
            "prediction_seconds": prepared.prediction_seconds,
            "solve_seconds": prepared.solve_seconds,
        }

        def accumulate(diagnostics: Mapping[str, Any]) -> None:
            # Include decisions with no commands and proposals that lost a race.
            for name in policy_stats:
                policy_stats[name] += diagnostics.get(name, 0)

        def observe(events: tuple[Event, ...]) -> None:
            for event in events:
                if event.kind == "plan_applied":
                    for op in event.payload["operations"]:
                        if op["kind"] == "Grant":
                            entry = activity[op["query_id"]]
                            entry.first = entry.first or op["amount"]
                            entry.total += op["amount"]
                            entry.count += 1
                elif event.query_id is not None and event.kind == "query_terminal":
                    activity[event.query_id].recycled += event.payload["recycled"]
                elif (
                    event.query_id is not None
                    and event.kind == "execution_state"
                    and event.payload["status"] == "waiting_budget"
                ):
                    activity[event.query_id].waits += 1

        started = time.monotonic()
        rt = self.runtime
        rt.create_pool(PoolSpec(pool, budget, self.backend_id))
        try:
            with ExitStack() as stack:
                recorder = None
                if self.event_dir:
                    recorder = stack.enter_context(
                        JsonlRecorder(
                            rt,
                            pool,
                            self.event_dir / pool / "events.jsonl",
                            decisions_only=self.decisions_only,
                        )
                    )
                for sid, req in requests.items():
                    spec = QuerySpec(qids[sid], pool, req.cap)
                    if amounts is not None and not amounts[qids[sid]]:
                        rt.skip_query(spec)
                    else:
                        rt.add_query(spec, req.request)
                # Lazy backends confirm capabilities while registering the batch.
                # Check the entire policy horizon before any grant or forward.
                if budget and requirement is not None:
                    rt.backend_capabilities(self.backend_id).require_features(requirement)
                data = {
                    q: {"sample_id": s, "prompt_tokens": len(requests[s].ids)}
                    for s, q in qids.items()
                }
                runner = stack.enter_context(
                    Runner(
                        rt,
                        pool,
                        prepared.policy,
                        query_data=data,
                        recorder=recorder,
                        track_prefixes=self.track_prefixes or prepared.track_prefixes,
                        observe=observe,
                        on_diagnostics=accumulate,
                    )
                )
                runner_start = time.monotonic()
                state = runner.run()
                runner_seconds = time.monotonic() - runner_start
                if state is RunState.WAITING_FOR_CONTROL:
                    raise NoProgress(f"{stage} requires external control")
                snapshot = rt.snapshot(pool)
                amounts = prepared.committed_allocations()
                rows = {}
                usage: dict[str, float] = {}
                for sid, req in requests.items():
                    qid = qids[sid]
                    result = rt.result(qid)
                    for name, value in vars(result.feature_usage).items():
                        usage[name] = usage.get(name, 0) + value
                    account = snapshot.queries[qid]
                    if (
                        account.lifecycle is not Lifecycle.TERMINAL
                        or result.reason is None
                        or len(result.token_ids) != account.consumed
                    ):
                        raise RuntimeError(f"unsettled request {qid}")
                    rows[sid] = StageResult(
                        qid,
                        req.ids,
                        result.token_ids,
                        self.model.reasoning_text(result.token_ids)
                        if stage == "reasoning"
                        else self.model.adapter.decode(result.token_ids),
                        result.reason,
                        amounts[qid] if amounts is not None else None,
                        req.cap,
                        result.prefill_count,
                        result.recomputed_tokens,
                        result.preemptions,
                        result.request_identity,
                        activity[qid].first,
                        activity[qid].count,
                        activity[qid].total,
                        activity[qid].recycled,
                        activity[qid].waits,
                    )
                consumed = sum(row.output_tokens for row in rows.values())
                if snapshot.in_flight or snapshot.consumed != consumed or consumed > budget:
                    raise RuntimeError(f"inconsistent {stage} accounting")
                stats: dict[str, float] = {
                    "decisions": runner.decisions,
                    "decision_seconds": runner.decision_seconds,
                    "plans": len(runner.history),
                    "conflicts": sum(
                        r["result"].status is PlanStatus.CONFLICT for r in runner.history
                    ),
                    **policy_stats,
                    **usage,
                    **runner.feature_stats,
                    "preparation_seconds": prepared.prediction_seconds + prepared.solve_seconds,
                }
                return StageRun(
                    MappingProxyType(rows),
                    snapshot,
                    time.monotonic() - started,
                    runner_seconds,
                    prepared.method_id,
                    MappingProxyType(stats),
                )
        finally:
            rt.close_pool(pool)
            rt.release_pool(pool)
