"""Inference consumes ephemeral backend rows. Only the small FP32 head is loaded."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...common.prefix_weights import read_weights


class LiveFinishPredictor:
    def __init__(self, path: Path, model_sha256: str):
        import torch
        from safetensors.torch import load

        from .model import head

        self.interval, self.cap, self.width, network, data = read_weights(
            path, model_sha256, owner="live_finish", name="LiveFinish", schema="survival_v1"
        )
        with torch.random.fork_rng(devices=[]):
            model = head(self.width, self.cap // self.interval, **network)
        model.load_state_dict(load(data))
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("nonfinite LiveFinish weights")
        self.model = model.eval().requires_grad_(False)

    def predict(self, values: Any) -> list[list[float]]:
        import torch

        from .model import cdf

        if values.ndim != 2 or values.shape[1] != self.width or values.dtype != torch.bfloat16:
            raise ValueError("incompatible LiveFinish hidden states")
        with torch.inference_mode():
            return cdf(self.model(values.to(device="cpu", dtype=torch.float32))).tolist()
