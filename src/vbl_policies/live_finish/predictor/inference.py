"""Inference consumes ephemeral backend rows. Only the small FP32 head is loaded."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from vbl.models import LAST_HIDDEN

from ...common.scheduling import positive


class LiveFinishPredictor:
    def __init__(self, path: Path):
        import torch
        from safetensors.torch import load

        from .model import head

        checkpoint = json.loads(path.read_text())
        meta, spec = checkpoint["metadata"], checkpoint["model"]
        if meta["method_id"] != "live_finish" or spec.get("owner") != "live_finish":
            raise ValueError("wrong predictor owner for LiveFinish")
        if (
            spec.get("schema") != "survival_v1"
            or spec.get("feature") != LAST_HIDDEN
            or meta.get("representation") != LAST_HIDDEN
        ):
            raise ValueError("incompatible LiveFinish feature or schema")
        self.interval = positive(meta["interval"], "interval")
        self.cap = positive(meta["hard_cap"], "hard_cap")
        self.width = positive(spec["width"], "width")
        if self.cap % self.interval or spec["weights"] != "head.safetensors":
            raise ValueError("invalid LiveFinish grid or checkpoint")
        data = (path.parent / spec["weights"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError("LiveFinish weights changed")
        with torch.random.fork_rng(devices=[]):
            model = head(self.width, self.cap // self.interval, **spec["network"])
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
