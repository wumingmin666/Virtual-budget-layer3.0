"""One exact multiple-choice knapsack per batch. No online replanning."""

from __future__ import annotations

from pathlib import Path

from ..common.initial import INITIAL_SOURCE, initial_options, observed_fixed, validate_batch
from ..common.numeric import check_vector
from ..common.optimization import knapsack
from ..preparation import PolicyBatch, PreparedPolicy
from .predictor import KnapsackFinishPredictor
from .protocol import protocol


def allocate(batch: PolicyBatch, curves, interval: int) -> dict[str, int]:
    """Use only reachable trained endpoints. Unused budget stays in the pool."""
    if type(interval) is not int or interval <= 0 or batch.budget < 0:
        raise ValueError("invalid interval or budget")
    options = {}
    for member, curve in zip(batch.members, curves, strict=True):
        if member.query_id in options or not 0 < member.hard_cap <= interval * len(curve):
            raise ValueError("duplicate request or insufficient predictor coverage")
        check_vector(curve, len(curve), cdf=True)
        limit = min(member.hard_cap, batch.budget) // interval
        options[member.query_id] = {
            0: 0.0,
            **{i * interval: curve[i - 1] for i in range(1, limit + 1)},
        }
    return knapsack(options, batch.budget)


class KnapsackFinishPolicy:
    needs_prompt = True
    feature_source = INITIAL_SOURCE

    def __init__(self, model: KnapsackFinishPredictor):
        self.model = model

    def prepare(self, batch: PolicyBatch) -> PreparedPolicy:
        validate_batch(batch, self.model.cap)
        return observed_fixed(
            batch,
            "knapsack_finish",
            self.model.batch_cdf,
            lambda curves: allocate(batch, curves, self.model.interval),
        )


def load(checkpoint: Path, *, model_sha256: str | None = None) -> KnapsackFinishPolicy:
    return KnapsackFinishPolicy(KnapsackFinishPredictor(checkpoint, model_sha256))


def prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol):
    if options:
        raise ValueError("knapsack_finish takes no scheduling options")
    if meta.get("forecast_protocol") != protocol(cfg):
        raise ValueError("knapsack_finish: prompt or sampling protocol mismatch")
    if cfg["workflow"]["reasoning_hard_cap"] > meta["hard_cap"]:
        raise ValueError("knapsack_finish: requested cap exceeds trained coverage")
    return initial_options(cfg, meta, model_sha)
