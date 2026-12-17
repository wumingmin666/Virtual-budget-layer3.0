from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any


def freeze(value: Any) -> Any:
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    if isinstance(value, set):
        return frozenset(freeze(v) for v in value)
    return value


class Lifecycle(str, Enum):
    OPEN = "open"
    CLOSING = "closing"
    TERMINAL = "terminal"


class Blocker(str, Enum):
    BUDGET = "budget"
    POLICY_HOLD = "policy_hold"


class Exhaustion(str, Enum):
    WAIT = "wait"
    FINISH = "finish"


class Reason(str, Enum):
    EOS = "natural_eos"
    HARD_CAP = "hard_cap"
    BUDGET = "virtual_budget_exhausted"
    POOL_BUDGET = "pool_budget_exhausted"
    CANCELLED = "cancelled"
    POLICY = "policy_finished"
    ERROR = "backend_error"
    POOL_CLOSED = "pool_closed"


class PlanStatus(str, Enum):
    APPLIED = "applied"
    REJECTED = "rejected"
    CONFLICT = "conflict"


@dataclass(frozen=True)
class PoolSpec:
    pool_id: str
    total_budget: int
    backend_id: str = "default"
    event_capacity: int = 16384


@dataclass(frozen=True)
class QuerySpec:
    query_id: str
    pool_id: str
    hard_cap: int
    on_exhaustion: Exhaustion = Exhaustion.WAIT
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", freeze(self.metadata))


@dataclass(frozen=True)
class Grant:
    query_id: str
    amount: int


@dataclass(frozen=True)
class Reclaim:
    query_id: str
    amount: int


@dataclass(frozen=True)
class Transfer:
    source: str
    target: str
    amount: int


@dataclass(frozen=True)
class Hold:
    query_id: str


@dataclass(frozen=True)
class Resume:
    query_id: str


@dataclass(frozen=True)
class Finish:
    query_id: str
    reason: Reason = Reason.POLICY


Operation = Grant | Reclaim | Transfer | Hold | Resume | Finish


@dataclass(frozen=True)
class CommandPlan:
    plan_id: str
    pool_id: str
    expected_control_version: int
    operations: tuple[Operation, ...]
    expected_consumed: Mapping[str, int] = field(default_factory=dict)
    expected_generation: str | None = None
    expected_event_sequence: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "operations", tuple(self.operations))
        object.__setattr__(self, "expected_consumed", freeze(self.expected_consumed))


@dataclass(frozen=True)
class QuerySnapshot:
    query_id: str
    remaining: int
    in_flight: int
    consumed: int
    hard_cap: int
    lifecycle: Lifecycle
    blockers: frozenset[Blocker]
    terminal_reason: Reason | None
    metadata: Mapping[str, Any]
    has_received_credit: bool = False

    @property
    def eligible(self) -> bool:
        return self.lifecycle is Lifecycle.OPEN and not self.blockers and self.in_flight == 0

    @property
    def quiescent(self) -> bool:
        return self.in_flight == 0

    @property
    def status(self) -> str:
        if self.lifecycle is not Lifecycle.OPEN:
            return self.lifecycle.value
        if Blocker.POLICY_HOLD in self.blockers:
            return "held"
        if Blocker.BUDGET in self.blockers:
            return "waiting_budget" if self.quiescent else "budget_draining"
        return "running" if self.in_flight else "ready"


@dataclass(frozen=True)
class PoolSnapshot:
    pool_id: str
    backend_id: str
    total_budget: int
    consumed: int
    in_flight: int
    unallocated: int
    control_version: int
    event_sequence: int
    closed: bool
    queries: Mapping[str, QuerySnapshot]
    generation: str = ""

    @property
    def invariant_total(self) -> int:
        return (
            self.consumed
            + self.in_flight
            + self.unallocated
            + sum(q.remaining for q in self.queries.values())
        )

    @property
    def exhausted(self) -> bool:
        return self.consumed == self.total_budget and self.in_flight == 0


@dataclass(frozen=True)
class TokenCounts:
    """Accepted output counts at one ledger boundary; no copied token history."""

    pool_id: str
    event_sequence: int
    counts: Mapping[str, int]


@dataclass(frozen=True)
class PlanResult:
    plan_id: str
    status: PlanStatus
    control_version: int
    event_sequence: int
    reason: str | None = None


@dataclass(frozen=True)
class Permit:
    permit_id: str
    query_id: str
    authorized: int = 1


@dataclass(frozen=True)
class Blocked:
    query_id: str
    reasons: frozenset[Blocker]
    in_flight: int


@dataclass(frozen=True)
class Closed:
    query_id: str
    reason: Reason | None


@dataclass(frozen=True)
class Observation:
    token_ids: tuple[int, ...] = ()
    text_delta: str | None = None

    def __post_init__(self) -> None:
        if self.text_delta is not None and not isinstance(self.text_delta, str):
            raise ValueError("text_delta must be a string")
        object.__setattr__(self, "token_ids", tuple(self.token_ids))


@dataclass(frozen=True)
class Settlement:
    permit_id: str
    committed: int
    refunded: int
    query: QuerySnapshot


@dataclass(frozen=True)
class Event:
    sequence: int
    kind: str
    pool_id: str
    query_id: str | None
    control_version: int
    monotonic_ns: int
    payload: Mapping[str, Any]
