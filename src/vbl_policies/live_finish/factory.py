"""LiveFinish loads a survival head only. The generation backend owns the backbone."""

import os
from pathlib import Path

from .policy import LiveFinishPolicy
from .predictor import LiveFinishPredictor
from .protocol import protocol


def prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol):
    if meta.get("forecast_protocol") != protocol(cfg):
        raise ValueError("live_finish: incompatible checkpoint, prompt or sampling")
    if cfg["workflow"]["reasoning_hard_cap"] > meta["hard_cap"]:
        raise ValueError("live_finish: requested cap exceeds trained coverage")
    if cfg["model"]["backend"] != "vllm" or os.getenv("VLLM_USE_V2_MODEL_RUNNER") != "0":
        raise ValueError("live_finish requires patched vLLM with VLLM_USE_V2_MODEL_RUNNER=0")
    return {}


def load(
    checkpoint: Path, quantum: int = 16, capacity: int = 32, *, cache_predictions: bool = True
) -> LiveFinishPolicy:
    return LiveFinishPolicy(
        LiveFinishPredictor(checkpoint), quantum, capacity, cache_predictions=cache_predictions
    )
