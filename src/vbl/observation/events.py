from __future__ import annotations

import threading
from collections import deque

from ..errors import EventGap
from ..types import Event


class Journal:
    """Bounded, replayable journal. Reading an overwritten cursor always fails."""

    def __init__(self, capacity: int) -> None:
        self.events: deque[Event] = deque(maxlen=capacity)
        self.condition = threading.Condition()
        self.sequence = 0

    def append(self, event: Event) -> None:
        with self.condition:
            self.events.append(event)
            self.sequence = event.sequence
            self.condition.notify_all()

    def read(self, after: int, until: int | None = None) -> tuple[Event, ...]:
        with self.condition:
            if self.events and after < self.events[0].sequence - 1:
                raise EventGap(f"cursor {after}; earliest retained event {self.events[0].sequence}")
            end = self.sequence if until is None else until
            if after > self.sequence or end > self.sequence or end < after:
                raise ValueError("event cursor is outside the journal")
            # Most consumers read only the newest iteration. Do not scan the entire ring.
            selected = []
            for event in reversed(self.events):
                if event.sequence <= after:
                    break
                if event.sequence <= end:
                    selected.append(event)
            selected.reverse()
            return tuple(selected)


class Subscription:
    def __init__(self, journal: Journal, cursor: int) -> None:
        self.journal = journal
        self.cursor = cursor
        self.closed = False

    def drain(self, until: int | None = None) -> tuple[Event, ...]:
        if self.closed:
            raise RuntimeError("subscription is closed")
        events = self.journal.read(self.cursor, until)
        if events:
            self.cursor = events[-1].sequence
        return events

    def wait(self, timeout: float | None = None) -> bool:
        with self.journal.condition:
            return self.journal.condition.wait_for(
                lambda: self.closed or self.journal.sequence > self.cursor, timeout
            )

    def close(self) -> None:
        with self.journal.condition:
            self.closed = True
            self.journal.condition.notify_all()
