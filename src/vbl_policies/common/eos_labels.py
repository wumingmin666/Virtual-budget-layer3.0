"""Per-question soft targets, private feature cache and held-out model selection."""

from __future__ import annotations

import torch


def targets(rows, cap: int, interval: int, draws: int) -> torch.Tensor:
    if cap <= 0 or interval <= 0 or cap % interval or draws < 1 or not rows:
        raise ValueError("invalid training grid or sample count")
    counts = torch.zeros(len(rows), cap // interval + 1)
    for i, row in enumerate(rows):
        samples = row["draws"]
        if len(samples) != draws or len({s["seed"] for s in samples}) != draws:
            raise ValueError("missing or duplicate draws")
        for sample in samples:
            n, eos = sample["length"], sample["eos"]
            if (
                type(n) is not int
                or type(eos) is not bool
                or not 0 < n <= cap
                or (not eos and n != cap)
            ):
                raise ValueError("invalid or incomplete trajectory")
            counts[i, (n - 1) // interval if eos else -1] += 1
    return counts / draws
