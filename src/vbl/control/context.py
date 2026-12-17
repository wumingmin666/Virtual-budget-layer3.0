"""Drain only through the observed sequence. Materialize prefixes on decisions only."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..errors import EventGap
from ..runtime import VBLRuntime
from ..types import Event, PlanResult, PoolSnapshot, freeze
from .policy import PolicyContext


class ContextBuilder:
    def __init__(
        self,
        runtime: VBLRuntime,
        pool_id: str,
        query_data: Mapping[str, Any] | None,
        track_prefixes: bool,
        max_pending_events: int,
    ):
        if max_pending_events < 1:
            raise ValueError("positive max_pending_events required")
        self.subscription = runtime.subscribe(pool_id, after=0)
        self.query_data = freeze(query_data or {})
        self.prefixes: dict[str, list[int]] = {}
        self.track_prefixes = track_prefixes
        self.limit = max_pending_events
        self.pending: list[Event] = []

    def collect(self, snapshot: PoolSnapshot) -> tuple[Event, ...]:
        events = self.subscription.drain(until=snapshot.event_sequence)
        if len(self.pending) + len(events) > self.limit:
            self.subscription.close()
            raise EventGap("controller pending-event limit exceeded")
        self.pending.extend(events)
        if self.track_prefixes:
            for e in events:
                if e.kind == "tokens_committed" and e.query_id is not None:
                    self.prefixes.setdefault(e.query_id, []).extend(e.payload["token_ids"])
        return events

    def context(self, snapshot: PoolSnapshot, last: PlanResult | None) -> PolicyContext:
        return PolicyContext(
            snapshot, tuple(self.pending), freeze(self.prefixes), self.query_data, last
        )
