"""Bind the observation protocol and the natural-answer scoring rule."""

import os
from pathlib import Path

from vbl.errors import CapabilityError

from .policy import LiveCorrectPolicy
from .predictor import LiveCorrectPredictor
from .protocol import protocol


def prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol):
    if meta.get("forecast_protocol") != protocol(cfg):
        raise ValueError("LiveCorrect task, sampling or scoring protocol mismatch")
    if cfg["workflow"]["reasoning_hard_cap"] > meta["hard_cap"]:
        raise ValueError("LiveCorrect cap exceeds trained coverage")
    if cfg["model"]["backend"] != "vllm" or os.getenv("VLLM_USE_V2_MODEL_RUNNER") != "0":
        raise CapabilityError("LiveCorrect requires patched vLLM with VLLM_USE_V2_MODEL_RUNNER=0")
    if not model_sha or meta.get("model_sha256") != model_sha:
        raise ValueError("LiveCorrect model fingerprint mismatch")
    return {"model_sha256": model_sha}


def load(
    checkpoint: Path,
    quantum: int = 16,
    capacity: int = 8,
    *,
    model_sha256: str,
    cache_predictions: bool = True,
) -> LiveCorrectPolicy:
    model = LiveCorrectPredictor(checkpoint, model_sha256)
    return LiveCorrectPolicy(model, quantum, capacity, cache_predictions=cache_predictions)
