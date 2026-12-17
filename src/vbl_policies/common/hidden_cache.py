"""Per-question soft targets, private feature cache and held-out model selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def cached_features(folder: Path, rows, meta, encoder, batch_size: int, feature: str):
    prompts = [r["prompt"] for r in rows]
    key = [feature, meta["model_sha256"], meta["forecast_protocol"], prompts]
    name = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    path = folder / f"hidden-{name}.safetensors"
    checksum = path.with_suffix(".sha256")
    if checksum.exists():
        meta["cache_sha256"] = checksum.read_text().strip()
    if path.exists():
        if (
            meta.get("cache_sha256")
            and hashlib.sha256(path.read_bytes()).hexdigest() != meta["cache_sha256"]
        ):
            raise ValueError("cache checksum mismatch")
        data = load_file(path)["states"]
    else:
        chunks = [encoder(prompts[i : i + batch_size]) for i in range(0, len(prompts), batch_size)]
        data = torch.cat(chunks)
        temporary = path.with_suffix(".partial")
        save_file({"states": data}, temporary)
        temporary.replace(path)
        checksum.write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    if (
        data.dtype != torch.bfloat16
        or data.ndim != 2
        or data.shape[0] != len(rows)
        or not torch.isfinite(data).all()
    ):
        raise ValueError("invalid hidden cache")
    return data.float(), path
