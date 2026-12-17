from pathlib import Path

from vbl_datasets import Batch, GSM8KAdapter, JsonlAdapter
from vbl_tasks import numeric_value

from .manifest import digest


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
    if len(refs) != sum(len(b.inputs) for b in batches) or any(
        numeric_value(r.answer) is None for r in refs
    ):
        raise ValueError("unscorable references")
    return batches, refs
