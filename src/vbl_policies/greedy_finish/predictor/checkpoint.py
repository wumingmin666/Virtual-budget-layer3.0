"""GreedyFinish's frozen prompt representation and private completion heads."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from ..protocol import FEATURE
from .model import head


def load_head(folder: Path, spec: dict, classes: int) -> nn.Module:
    from safetensors.torch import load

    if spec["feature"] != FEATURE or spec["owner"] != "greedy_finish" or spec["schema"] != 2:
        raise ValueError("incompatible GreedyFinish feature or owner")
    name = spec["weights"]
    if Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError("invalid GreedyFinish weights path")
    data = (folder / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("GreedyFinish weights changed")
    with torch.random.fork_rng(devices=[]):
        model = head(spec["head"], spec["width"], classes, **spec.get("network", {}))
    model.load_state_dict(load(data))
    if not all(torch.isfinite(v).all() for v in model.parameters()):
        raise ValueError("nonfinite GreedyFinish weights")
    return model.eval().requires_grad_(False)
