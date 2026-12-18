"""Bind the observation protocol and the natural-answer scoring rule."""

from pathlib import Path

from .policy import LiveCorrectPolicy
from .predictor import LiveCorrectPredictor
from .protocol import protocol


def prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol):
    if meta.get("forecast_protocol") != protocol(cfg):
        raise ValueError("LiveCorrect task, sampling or scoring protocol mismatch")
    if cfg["workflow"]["reasoning_hard_cap"] > meta["hard_cap"]:
        raise ValueError("LiveCorrect cap exceeds trained coverage")
    if not model_sha or meta.get("model_sha256") != model_sha:
        raise ValueError("LiveCorrect model fingerprint mismatch")
    return {"model_sha256": model_sha}


def load(
    checkpoint: Path,
    quantum: int = 16,
    capacity: int = 8,
    *,
    model_sha256: str,
    allocation_step: int | None = None,
    cache_predictions: bool = True,
) -> LiveCorrectPolicy:
    model = LiveCorrectPredictor(checkpoint, model_sha256)
    return LiveCorrectPolicy(
        model,
        quantum,
        capacity,
        allocation_step=allocation_step,
        cache_predictions=cache_predictions,
    )
