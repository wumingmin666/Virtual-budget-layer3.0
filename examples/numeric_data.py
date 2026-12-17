"""Shared CLI configuration and streaming reference loading. Standard library only."""

from __future__ import annotations

import hashlib
import json
from itertools import islice
from pathlib import Path

from vbl_datasets import Batch, GSM8KAdapter, JsonlAdapter

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def data_config(config_path, data_path):
    config = load(config_path)
    if data_path:
        config["path"] = str(data_path)
        config["dataset_id"] = Path(data_path).stem
    return config


def dataset(config):
    fields = dict(config)
    fmt = fields.pop("format")
    path = ROOT / fields.pop("path")
    return {"gsm8k": GSM8KAdapter, "jsonl": JsonlAdapter}[fmt](path, **fields)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def batches(source, size, limit):
    if size <= 0 or (limit is not None and limit < 1):
        raise ValueError("positive batch size and limit required")
    rows = islice(source, limit)
    while group := tuple(islice(rows, size)):
        yield Batch(group)


def references(source, limit):
    for sample in islice(source, limit):
        if sample.reference:
            yield sample.reference
