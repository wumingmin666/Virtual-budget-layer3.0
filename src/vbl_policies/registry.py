"""Lazy loading keeps the baseline methods independent of training dependencies."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

from .common.scheduling import positive
from .fixed.policy import FixedPolicy
from .preparation import DirectFactory, PolicyFactory
from .round_robin import RoundRobinPolicy

LEARNED = (
    "greedy_finish",
    "knapsack_finish",
    "greedy_gain",
    "live_finish",
    "live_correct",
    "live_gain",
)
METHODS = ("fixed", "round_robin", *LEARNED)


def build_factory(
    method_id: str, *, checkpoint: Path | None = None, **options: Any
) -> PolicyFactory:
    if method_id not in METHODS:
        raise ValueError(f"unknown method: {method_id}")
    for key in ("quantum", "capacity", "window", "allocation_step"):
        if key in options:
            positive(options[key], key)
    if method_id in LEARNED:
        if checkpoint is None:
            raise ValueError(f"{method_id} requires its own checkpoint")
        module = import_module(f"vbl_policies.{method_id}")
        return module.load(checkpoint, **options)
    if checkpoint is not None:
        raise ValueError("unexpected predictor")
    if method_id == "fixed":
        return DirectFactory(FixedPolicy(**options))
    if method_id == "round_robin":
        return RoundRobinPolicy(**options)
    raise ValueError(f"registered method has no factory: {method_id}")


def prepare_options(name, cfg, meta, model_dir, model_sha, options, protocol):
    """Resolve method-specific requirements before any backend is started."""
    if name not in LEARNED:
        raise ValueError("unknown learned method")
    module = import_module(f"vbl_policies.{name}")
    return module.prepare_options(cfg, meta, model_dir, model_sha, options, protocol)
