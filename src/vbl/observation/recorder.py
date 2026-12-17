"""Persist immutable event batches off the execution path."""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..types import Event

if TYPE_CHECKING:
    from ..runtime import VBLRuntime


def plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [plain(v) for v in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    return value


class JsonlRecorder:
    def __init__(
        self,
        runtime: VBLRuntime,
        pool_id: str,
        path: Path,
        *,
        capacity: int = 256,
        decisions_only: bool = False,
    ):
        if capacity < 1:
            raise ValueError("positive recorder capacity required")
        self.decisions_only = decisions_only
        self.subscription = runtime.subscribe(pool_id, after=0)
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[Any] = queue.Queue(capacity)
        self._error: BaseException | None = None
        self._closed = False
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._write, daemon=True, name="vbl-jsonl")
        self._worker.start()

    def _check(self) -> None:
        if self._error is not None:
            raise OSError(f"event persistence failed: {self.path}") from self._error

    def _put(self, value: Any) -> None:
        while True:
            self._check()
            try:
                self._queue.put(value, timeout=0.05)
                self._check()
                return
            except queue.Full:
                continue

    def _write(self) -> None:
        try:
            with self.path.open("w", buffering=65536) as output:
                while True:
                    if self._stop.is_set():
                        return
                    try:
                        item = self._queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if item is None:
                        output.flush()
                        return
                    # Runtime events are deeply immutable and safe to serialize here.
                    # Decisions were copied at enqueue time because callers may mutate them.
                    if isinstance(item, Event):
                        item = {"type": "event", **plain(item)}
                    output.write(json.dumps(item, ensure_ascii=False) + "\n")
        except BaseException as exc:
            self._error = exc

    def flush_boundary(self) -> None:
        if self._closed:
            raise RuntimeError("recorder is closed")
        self._check()
        # A cursor gap raises rather than silently constructing an incomplete history.
        for event in self.subscription.drain():
            if not self.decisions_only or event.kind == "plan_applied":
                self._put(event)

    def record_decision(self, value: Mapping[str, Any]) -> None:
        self._put({"type": "decision", **plain(value)})

    def close(self) -> None:
        if self._closed:
            self._check()
            return
        try:
            self.flush_boundary()
            self._put(None)
            while self._worker.is_alive():
                self._worker.join(0.05)
                self._check()
            self._check()
        finally:
            self._stop.set()
            self._worker.join(timeout=1)
            self._closed = True
            self.subscription.close()

    def __enter__(self) -> JsonlRecorder:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
