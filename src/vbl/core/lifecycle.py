from __future__ import annotations

from dataclasses import dataclass

from ..types import (
    Blocker,
    Exhaustion,
    Lifecycle,
    QuerySnapshot,
    QuerySpec,
    Reason,
)


@dataclass
class Account:
    spec: QuerySpec
    remaining: int = 0
    in_flight: int = 0
    consumed: int = 0
    held: bool = False
    has_received_credit: bool = False
    lifecycle: Lifecycle = Lifecycle.OPEN
    reason: Reason | None = None

    @property
    def eligible(self) -> bool:
        return (
            self.lifecycle is Lifecycle.OPEN
            and self.remaining > 0
            and not self.held
            and not self.in_flight
        )

    @property
    def finish_on_empty(self) -> bool:
        return (
            self.lifecycle is Lifecycle.OPEN
            and self.spec.on_exhaustion is Exhaustion.FINISH
            and not self.remaining
            and not self.in_flight
            and not self.held
        )

    def snapshot(self) -> QuerySnapshot:
        blockers = set()
        if not self.remaining and self.lifecycle is Lifecycle.OPEN:
            blockers.add(Blocker.BUDGET)
        if self.held and self.lifecycle is Lifecycle.OPEN:
            blockers.add(Blocker.POLICY_HOLD)
        return QuerySnapshot(
            self.spec.query_id,
            self.remaining,
            self.in_flight,
            self.consumed,
            self.spec.hard_cap,
            self.lifecycle,
            frozenset(blockers),
            self.reason,
            self.spec.metadata,
            self.has_received_credit,
        )
