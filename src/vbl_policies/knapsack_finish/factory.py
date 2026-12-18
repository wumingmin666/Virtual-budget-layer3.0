"""Assemble KnapsackFinish from its private predictor and validate run options."""

from pathlib import Path

from ..common.initial import initial_options
from .policy import KnapsackFinishPolicy
from .predictor import KnapsackFinishPredictor
from .protocol import protocol


def load(
    checkpoint: Path, *, allocation_step: int | None = None, model_sha256: str | None = None
) -> KnapsackFinishPolicy:
    return KnapsackFinishPolicy(KnapsackFinishPredictor(checkpoint, model_sha256), allocation_step)


def prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol):
    if options.keys() - {"allocation_step"}:
        raise ValueError("knapsack_finish unknown scheduling options")
    if meta.get("forecast_protocol") != protocol(cfg):
        raise ValueError("knapsack_finish: prompt or sampling protocol mismatch")
    if cfg["workflow"]["reasoning_hard_cap"] > meta["hard_cap"]:
        raise ValueError("knapsack_finish: requested cap exceeds trained coverage")
    return initial_options(meta, model_sha)
