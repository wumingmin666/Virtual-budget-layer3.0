"""Bind the first post-Prefill forecast to one GreedyFinish scheduling session."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import perf_counter

from vbl.control import PolicyContext, PolicyDecision
from vbl.models import FeatureRequest

from ..common.initial import (
    initial_options,
    initial_requirement,
    initial_rows,
    prompt_states,
    validate_batch,
)
from ..preparation import PolicyBatch, PreparedPolicy
from .config import GreedyFinishConfig
from .policy import GreedyFinishPolicy
from .predictor import GreedyFinishPredictor
from .protocol import protocol


def prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol):
    if meta.get("forecast_protocol") != protocol(cfg):
        raise ValueError("greedy_finish: prompt or sampling protocol mismatch")
    if cfg["workflow"]["reasoning_hard_cap"] > meta["hard_cap"]:
        raise ValueError("greedy_finish: requested cap exceeds trained coverage")
    return initial_options(meta, model_sha)


class _Session:
    def __init__(
        self, batch: PolicyBatch, model: GreedyFinishPredictor, config: GreedyFinishConfig
    ):
        self.batch = batch
        self.model = model
        self.config = config
        self.scheduler: GreedyFinishPolicy | None = None

    def observations(self, context: PolicyContext) -> tuple[FeatureRequest, ...]:
        if self.scheduler is not None:
            return ()
        return initial_rows(self.batch, context)

    def decide(self, context: PolicyContext) -> PolicyDecision:
        if self.scheduler is not None:
            return self.scheduler.decide(context)
        start = perf_counter()
        caps = self.batch.caps
        curves = self.model.batch_cdf(prompt_states(self.batch, context), list(caps.values()))
        forecasts = dict(zip(caps, curves, strict=True))
        # Only the distribution survives this decision, including across plan conflicts.
        self.scheduler = GreedyFinishPolicy(
            forecasts,
            interval=self.model.interval,
            quantum=self.config.quantum,
            capacity=self.config.capacity,
        )
        elapsed = perf_counter() - start
        decision = self.scheduler.decide(context)
        return replace(
            decision,
            diagnostics={
                **decision.diagnostics,
                "curves": forecasts,
                "prediction_calls": 1,
                "prediction_seconds": elapsed,
                "positions": {m.query_id: len(m.prompt_ids) - 1 for m in self.batch.members},
            },
        )


class Factory:
    needs_prompt = True

    def __init__(self, model: GreedyFinishPredictor, quantum: int, capacity: int):
        self.feature_requirement = initial_requirement(model)
        self.model = model
        self.config = GreedyFinishConfig(quantum, capacity)

    def prepare(self, batch: PolicyBatch) -> PreparedPolicy:
        validate_batch(batch, self.model.cap)
        return PreparedPolicy(_Session(batch, self.model, self.config), "greedy_finish")


def load(
    checkpoint: Path, quantum: int = 16, capacity: int = 32, *, model_sha256: str | None = None
) -> Factory:
    return Factory(GreedyFinishPredictor(checkpoint, model_sha256), quantum, capacity)
