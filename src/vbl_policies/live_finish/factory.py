"""LiveFinish loads a survival head only. The generation backend owns the backbone."""

from pathlib import Path

from .policy import LiveFinishPolicy
from .predictor import LiveFinishPredictor
from .protocol import protocol


def prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol):
    if meta.get("forecast_protocol") != protocol(cfg):
        raise ValueError("live_finish: incompatible checkpoint, prompt or sampling")
    if cfg["workflow"]["reasoning_hard_cap"] > meta["hard_cap"]:
        raise ValueError("live_finish: requested cap exceeds trained coverage")
    if not model_sha or meta.get("model_sha256") != model_sha:
        raise ValueError("LiveFinish model fingerprint mismatch")
    return {"model_sha256": model_sha}


def load(
    checkpoint: Path,
    quantum: int = 16,
    capacity: int = 32,
    *,
    model_sha256: str,
    allocation_step: int | None = None,
    cache_predictions: bool = True,
) -> LiveFinishPolicy:
    return LiveFinishPolicy(
        LiveFinishPredictor(checkpoint, model_sha256),
        quantum,
        capacity,
        allocation_step=allocation_step,
        cache_predictions=cache_predictions,
    )
