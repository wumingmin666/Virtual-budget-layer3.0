"""One synchronous policy driver. Backend execution stays on the caller's thread."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from enum import Enum
from typing import Any
from uuid import uuid4

from ..errors import ConflictError, NoProgress, PlanRejected, ValidationError
from ..observation import JsonlRecorder
from ..runtime import VBLRuntime
from ..types import CommandPlan, Event, Lifecycle, PlanResult, PlanStatus, PoolSnapshot, Reason
from .context import ContextBuilder
from .policy import Policy, PolicyContext, PolicyDecision


def _check_diagnostics(value: object) -> None:
    # No feature objects, tensors or backend references in persistent history.
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_diagnostics(key)
            _check_diagnostics(item)
    elif isinstance(value, tuple):
        for item in value:
            _check_diagnostics(item)
    elif value is not None and not isinstance(value, (int, float, str, bool)):
        raise ValidationError("feature policy diagnostics must contain only plain data")


class RunState(str, Enum):
    PROGRESSED = "progressed"
    WAITING_FOR_CONTROL = "waiting_for_control"
    COMPLETE = "complete"
    BUDGET_EXHAUSTED = "budget_exhausted"


class Runner:
    def __init__(
        self,
        runtime: VBLRuntime,
        pool_id: str,
        policy: Policy,
        *,
        query_data: Mapping[str, Any] | None = None,
        track_prefixes: bool = False,
        every_tokens: int | None = 1024,
        max_pending_events: int = 16384,
        recorder: JsonlRecorder | None = None,
        observe: Callable[[tuple[Event, ...]], None] | None = None,
        on_diagnostics: Callable[[Mapping[str, Any]], None] | None = None,
    ):
        if every_tokens is not None and every_tokens < 1:
            raise ValueError("every_tokens must be positive")
        self.runtime = runtime
        self.pool_id = pool_id
        self.policy = policy
        self.builder = ContextBuilder(
            runtime, pool_id, query_data, track_prefixes, max_pending_events
        )
        self.recorder = recorder
        self.observe = observe
        self.on_diagnostics = on_diagnostics
        self.decisions = 0
        self.decision_seconds = 0.0
        self.every_tokens = every_tokens
        self._last_tokens: int | None = None
        self.last_result: PlanResult | None = None
        self.history: list[dict[str, Any]] = []
        self._conflicts = 0
        self._idle_steps = 0

        self.feature_stats: dict[str, float] = {
            "observation_calls": 0,
            "observation_rows": 0,
            "observation_conflicts": 0,
            "observation_seconds": 0,
        }

    def _retry(self) -> bool:
        self._conflicts += 1
        if self._conflicts >= 16:
            raise NoProgress("16 consecutive plan conflicts")
        return False

    def _decide(self, context: PolicyContext) -> PolicyDecision:
        declare = getattr(self.policy, "observations", None)
        if declare is None:
            return self.policy.decide(context)
        s = context.snapshot
        if (
            s.closed
            or s.exhausted
            or not any(q.lifecycle is Lifecycle.OPEN for q in s.queries.values())
        ):
            return PolicyDecision()
        rows = tuple(declare(context))
        if not rows:
            return self.policy.decide(context)
        self.feature_stats["observation_calls"] += 1
        self.feature_stats["observation_rows"] += len(rows)
        start = time.monotonic()
        try:
            batch = self.runtime.observe(self.pool_id, rows, expected_snapshot=s)
        finally:
            self.feature_stats["observation_seconds"] += time.monotonic() - start
        with batch:
            if self.runtime.snapshot(self.pool_id) != s:
                raise ConflictError("observation no longer current")
            return self.policy.decide(replace(context, features=batch))

    def _plan(self, s: PoolSnapshot) -> bool:
        events = self.builder.collect(s)
        if self.observe:
            self.observe(events)
        ready = (
            self._last_tokens is None
            or self._conflicts
            or (self.every_tokens and s.consumed - self._last_tokens >= self.every_tokens)
            or any(
                e.kind in ("query_added", "query_terminal", "plan_applied")
                or (e.kind == "execution_state" and e.payload["status"] == "waiting_budget")
                for e in events
            )
        )
        if not ready:
            return True
        context = self.builder.context(s, self.last_result)
        start = time.monotonic()
        previous_seconds = self.feature_stats["observation_seconds"]
        observing = hasattr(self.policy, "observations")
        try:
            decision = self._decide(context)
        except ConflictError:
            if not observing:
                raise
            self.feature_stats["observation_conflicts"] += 1
            return self._retry()
        duration = time.monotonic() - start
        duration -= self.feature_stats["observation_seconds"] - previous_seconds
        if observing:
            _check_diagnostics(decision.diagnostics)
        if self.on_diagnostics:
            self.on_diagnostics(decision.diagnostics)
        self.decisions += 1
        self.decision_seconds += duration
        self._last_tokens = s.consumed
        if not decision.operations:
            if observing and self.runtime.snapshot(self.pool_id) != s:
                return self._retry()
            self.builder.pending.clear()
            self._conflicts = 0
            return True
        expected = dict(decision.expected_consumed)
        if observing:
            # Cached forecasts can affect the plan even without a new observation.
            for k, q in s.queries.items():
                if q.lifecycle is Lifecycle.OPEN:
                    expected.setdefault(k, q.consumed)
        plan = CommandPlan(
            uuid4().hex,
            self.pool_id,
            s.control_version,
            decision.operations,
            expected,
            expected_generation=s.generation if observing else None,
            expected_event_sequence=s.event_sequence if observing else None,
        )
        result = self.last_result = self.runtime.apply_plan(plan)
        record = dict(
            plan_id=plan.plan_id,
            based_on=s.event_sequence,
            result=result,
            diagnostics=decision.diagnostics,
            expected_consumed=plan.expected_consumed,
            planning_seconds=duration,
        )
        self.history.append(record)
        if self.recorder:
            self.recorder.record_decision(record)
        if result.status is PlanStatus.REJECTED:
            raise PlanRejected(result.reason)
        if result.status is PlanStatus.CONFLICT:
            if not observing:
                self.builder.pending.clear()
            return self._retry()
        self.builder.pending.clear()
        applied = getattr(self.policy, "on_applied", None)
        if applied is not None:
            applied(plan, result)
        self._conflicts = 0
        return True

    def step(self) -> RunState:
        try:
            return self._step()
        finally:
            if self.recorder:
                self.recorder.flush_boundary()

    def _step(self) -> RunState:
        s = self.runtime.snapshot(self.pool_id)
        if not self._plan(s):
            return RunState.PROGRESSED
        s = self.runtime.snapshot(self.pool_id)
        if s.exhausted:
            for q in s.queries.values():
                if q.lifecycle is Lifecycle.OPEN:
                    self.runtime.gate.finish(q.query_id, Reason.POOL_BUDGET)
            self.runtime.cleanup(s.backend_id)
            if self.observe:
                self.observe(
                    self.builder.subscription.drain(
                        until=self.runtime.snapshot(self.pool_id).event_sequence
                    )
                )
            return RunState.BUDGET_EXHAUSTED
        if all(q.lifecycle is Lifecycle.TERMINAL for q in s.queries.values()):
            self.runtime.cleanup(s.backend_id)
            if self.observe:
                self.observe(self.builder.subscription.drain(until=s.event_sequence))
            return RunState.COMPLETE
        self.runtime.step(s.backend_id)
        after = self.runtime.snapshot(self.pool_id)
        if after.event_sequence != s.event_sequence:
            self._idle_steps = 0
            return RunState.PROGRESSED
        if not any(q.eligible for q in after.queries.values()):
            return RunState.WAITING_FOR_CONTROL
        # Chunked prefill may legitimately need several empty steps.
        self._idle_steps += 1
        if self._idle_steps > 4096:
            raise NoProgress("runnable backend produced no events")
        return RunState.PROGRESSED

    def run(self, max_steps: int = 100000) -> RunState:
        for _ in range(max_steps):
            state = self.step()
            if state is not RunState.PROGRESSED:
                return state
        raise NoProgress("runner step limit reached")

    def close(self) -> None:
        self.builder.subscription.close()

    def __enter__(self) -> Runner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
