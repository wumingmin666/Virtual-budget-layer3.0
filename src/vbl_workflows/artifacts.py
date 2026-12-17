"""Stream completed batches. A final manifest distinguishes complete and interrupted runs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

from vbl.observation.recorder import plain
from vbl_tasks import SampleKey

from .results import WorkflowResult

SCHEMA_VERSION = 1
_TOTAL_FIELDS = (
    "samples",
    "total_budget",
    "reasoning_budget",
    "answer_budget",
    "reasoning_tokens",
    "answer_tokens",
    "total_output_tokens",
    "unused_reasoning_budget",
    "unused_answer_budget",
    "forced_answer_queries",
    "failed_queries",
    "answer_prefill_input_tokens",
    "reasoning_seconds",
    "answer_seconds",
    "reasoning_runner_seconds",
    "answer_runner_seconds",
)


def _json(value: object) -> str:
    return json.dumps(plain(value), ensure_ascii=False, allow_nan=False)


class RunWriter:
    """Own a new directory. Only commit a complete manifest on normal exit."""

    def __init__(self, directory: str | Path, *, metadata: Mapping[str, Any] | None = None):
        self.directory = Path(directory)
        self.run_id = uuid4().hex
        self.metadata = dict(metadata or {})
        self._batches: list[dict[str, Any]] = []
        self._keys: set[SampleKey] = set()
        self._config: dict[str, Any] | None = None
        self._file: TextIO
        self._digest = hashlib.sha256()

    def __enter__(self) -> RunWriter:
        self.directory.mkdir(parents=True, exist_ok=False)
        self._file = (self.directory / "predictions.jsonl").open(
            "x", encoding="utf-8", newline="\n"
        )
        return self

    def append(self, result: WorkflowResult) -> None:
        key = result.predictions[0].key
        config = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "dataset_id": key.dataset_id,
            "split": key.split,
            "workflow": plain(result.configuration),
            "metadata": self.metadata,
        }
        if self._config is None:
            self._config = config
            (self.directory / "run_config.json").write_text(_json(config) + "\n", encoding="utf-8")
        elif self._config != config:
            raise ValueError("cannot mix workflow configurations or dataset versions")
        keys = [p.key for p in result.predictions]
        if len(set(keys)) != len(keys) or self._keys.intersection(keys):
            raise ValueError("duplicate prediction")
        self._keys.update(keys)
        for p in result.predictions:
            row = {
                "schema_version": SCHEMA_VERSION,
                "run_id": self.run_id,
                "batch_id": result.batch_id,
                **plain(p),
                "total_output_tokens": p.total_output_tokens,
            }
            line = _json(row) + "\n"
            self._file.write(line)
            self._digest.update(line.encode())
        self._file.flush()
        self._batches.append({**result.summary, "sample_ids": [k.sample_id for k in keys]})

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._file.close()
        complete = (
            exc_type is None and bool(self._batches) and all(b["complete"] for b in self._batches)
        )
        summary = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "complete": complete,
            "batches": self._batches,
            "sha256": self._digest.hexdigest(),
            "totals": {k: sum(b[k] for b in self._batches) for k in _TOTAL_FIELDS},
        }
        (self.directory / "workflow_summary.json").write_text(
            _json(summary) + "\n", encoding="utf-8"
        )
