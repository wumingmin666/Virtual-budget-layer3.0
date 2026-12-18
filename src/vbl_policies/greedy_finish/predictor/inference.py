"""Frozen GreedyFinish inference on observed prompt-end hidden states."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ...common.feature_identity import verified_feature
from ...common.initial import host_states
from ...common.numeric import check_vector


class GreedyFinishPredictor:
    def __init__(self, path: Path, model_sha256: str | None = None):
        record = json.loads(path.read_text(encoding="utf-8"))
        model = record["model"]
        meta = record["metadata"]
        if (
            model["schema"] != 2
            or model["owner"] != "greedy_finish"
            or meta["method_id"] != "greedy_finish"
        ):
            raise ValueError("greedy_finish: incompatible checkpoint owner or version")
        if not model_sha256 or model_sha256 != meta["model_sha256"]:
            raise ValueError("GreedyFinish requires the matching model fingerprint")
        verified_feature(meta, model["width"])
        from .checkpoint import load_head

        self.interval, self.cap = meta["interval"], meta["hard_cap"]
        if (
            self.interval <= 0
            or self.cap <= 0
            or self.cap % self.interval
            or meta["representation"] != "last_hidden_state"
        ):
            raise ValueError("invalid GreedyFinish feature or grid")
        self.network = load_head(path.parent, model, self.cap // self.interval + 1)
        self.width = model["width"]

    def batch_cdf(self, states: Any, caps: list[int]) -> list[tuple[float, ...]]:
        if not caps or any(not 0 < cap <= self.cap for cap in caps):
            raise ValueError("predictor hard cap exceeds trained coverage")
        from .model import forecast

        curves = [
            tuple(v)
            for v in forecast(self.network, host_states(states, len(caps), self.width)).tolist()
        ]
        for values in curves:
            check_vector(values, self.cap // self.interval, cdf=True)
        return curves
