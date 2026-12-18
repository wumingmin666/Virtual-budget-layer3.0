"""Assemble GreedyGain from its private predictor and validate run options."""

from pathlib import Path

from ..common.initial import initial_options
from .policy import GreedyGainPolicy, _step
from .predictor import GreedyGainPredictor
from .protocol import protocol


def load(
    checkpoint: Path,
    window: int | None = None,
    allocation_step: int | None = None,
    *,
    model_sha256: str | None = None,
) -> GreedyGainPolicy:
    return GreedyGainPolicy(GreedyGainPredictor(checkpoint, model_sha256), window, allocation_step)


def prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol):
    if meta.get("forecast_protocol") != protocol(cfg):
        raise ValueError("GreedyGain task, generation or scoring protocol mismatch")
    window = _step(
        meta["interval"], meta["hard_cap"], options.get("window"), options.get("allocation_step")
    )
    cap = cfg["workflow"]["reasoning_hard_cap"]
    if not window <= cap <= meta["hard_cap"]:
        raise ValueError("GreedyGain window or cap outside trained grid")
    if min(cfg["reasoning_budgets_per_query"]) < window:
        raise ValueError("need at least one window per request")
    return initial_options(meta, model_sha)
