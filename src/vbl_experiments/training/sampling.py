"""Fingerprint the ordered question sets independently of private method trajectories."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from vbl_datasets import Batch

from ..manifest import fingerprint


def questions(batches: Iterable[Batch]) -> dict[str, Any]:
    rows = {}
    for batch in batches:
        for sample in batch.samples:
            t = sample.task_input
            r = sample.reference
            if r is None or r.key != t.key or t.sample_id in rows or t.split == "test":
                raise ValueError("need unique non-test training questions with references")
            rows[t.sample_id] = [t.dataset_id, t.split, dict(t.inputs), r.answer]
    if not rows:
        raise ValueError("empty training set")
    return {"dataset_sha256": fingerprint(rows), "ids": sorted(rows)}
