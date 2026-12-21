from collections.abc import Iterable
from pathlib import Path
from typing import Any

from vbl_datasets import Batch, GSM8KAdapter, JsonlAdapter
from vbl_evaluation import build_scorer

from .manifest import digest, fingerprint


def batches_for(spec, size, count=None):
    path = Path(spec["path"])
    if digest(path) != spec["sha256"]:
        raise ValueError(f"dataset fingerprint mismatch {path}")
    cls = {"gsm8k": GSM8KAdapter, "jsonl": JsonlAdapter}[spec["format"]]
    data = list(
        cls(path, dataset_id=spec["dataset_id"], split=spec["split"], **spec.get("fields", {}))
    )
    start = spec.get("offset", 0)
    if (
        start < 0
        or start + spec["samples"] > len(data)
        or len(data) != spec.get("source_samples", spec["samples"])
        or not data
        or (count is not None and not 0 < count <= spec["samples"])
    ):
        raise ValueError("unexpected sample count")
    data = data[start : start + (count or spec["samples"])]
    return [Batch(tuple(data[i : i + size])) for i in range(0, len(data), size)]


def load_data(cfg):
    batches = batches_for(cfg["dataset"], cfg["batch_size"], cfg.get("limit"))
    refs = [ref for batch in batches for ref in batch.references]
    scorer = build_scorer(cfg.get("evaluation", {}))
    if len(refs) != sum(len(b.inputs) for b in batches) or any(
        not scorer.can_score_reference(r.answer) for r in refs
    ):
        raise ValueError("unscorable references")
    return batches, refs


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
