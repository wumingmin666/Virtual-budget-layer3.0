"""Load only the private FP32 head. Never retain the observed hidden states."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...common.prefix_weights import read_weights
from ...common.rolling import ForecastRow
from ..protocol import SCHEMA


class LiveCorrectPredictor:
    def __init__(self, path: Path, model_sha256: str):
        self.interval, self.cap, self.width, network, payload = read_weights(
            path, model_sha256, owner="live_correct", name="LiveCorrect", schema=SCHEMA
        )
        import torch
        from safetensors.torch import load

        from .model import head

        with torch.random.fork_rng(devices=[]):
            net = head(self.width, self.cap // self.interval, **network)
        net.load_state_dict(load(payload))
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise ValueError("nonfinite LiveCorrect weights")
        self.model = net.eval().requires_grad_(False)

    def predict(self, values: Any) -> list[ForecastRow]:
        import torch

        from .model import probabilities

        if (
            not isinstance(values, torch.Tensor)
            or values.ndim != 2
            or values.shape[1] != self.width
            or values.dtype != torch.bfloat16
        ):
            raise ValueError("incompatible LiveCorrect hidden states")
        with torch.inference_mode():
            inputs = values.to(device="cpu", dtype=torch.float32)
            logits = self.model(inputs)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite LiveCorrect logits")
            q, v, c, _, curves = probabilities(logits)
            return [
                ForecastRow(tuple(curve), dict(q=tuple(hazards), v=tuple(valid), c=correct))
                for curve, hazards, valid, correct in zip(
                    curves.tolist(), q.tolist(), v.tolist(), c.flatten().tolist(), strict=True
                )
            ]
