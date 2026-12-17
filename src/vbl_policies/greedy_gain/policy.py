"""Cross-window net gains, planned once at the registered prompt boundary."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..common.initial import INITIAL_SOURCE, initial_options, observed_fixed, validate_batch
from ..common.numeric import check_vector
from ..common.scheduling import positive
from ..preparation import PolicyBatch, PreparedPolicy
from .predictor import GreedyGainPredictor
from .protocol import protocol


def allocate(
    curves: Mapping[str, tuple[float, ...]],
    budget: int,
    window: int,
    *,
    jumps: list[int] | None = None,
) -> dict[str, int]:
    positive(window, "window")
    if budget < len(curves) * window or any(len(v) < 2 for v in curves.values()):
        raise ValueError("one initial window required for each query")
    for values in curves.values():
        check_vector(values, len(values))
    steps = dict.fromkeys(curves, 1)
    remaining = budget // window - len(curves)
    while remaining:
        best_score = 0.0
        choice = None
        # Strict comparison preserves registration order and then shortest span.
        for key, curve in curves.items():
            start = steps[key]
            for end in range(start + 1, min(len(curve), start + remaining + 1)):
                score = (curve[end] - curve[start]) / ((end - start) * window)
                if score > best_score:
                    best_score = score
                    choice = key, end
        if choice is None:
            break
        key, end = choice
        if jumps is not None:
            jumps.append(end - steps[key])
        remaining -= end - steps[key]
        steps[key] = end
    return {k: n * window for k, n in steps.items()}


class GreedyGainPolicy:
    needs_prompt = True
    feature_source = INITIAL_SOURCE

    def __init__(self, model: GreedyGainPredictor, window: int = 16):
        self.model = model
        self.window = positive(window, "window")
        if model.interval != window:
            raise ValueError("training interval differs from greedy window")

    def prepare(self, batch: PolicyBatch) -> PreparedPolicy:
        validate_batch(batch, self.model.cap, self.window)
        if batch.budget < len(batch.members) * self.window:
            raise ValueError("insufficient initial budget for GreedyGain")

        def solve(predictions: list[tuple[float, ...]]) -> dict[str, int]:
            curves = {
                m.query_id: v[: 1 + m.hard_cap // self.window]
                for m, v in zip(batch.members, predictions, strict=True)
            }
            return allocate(curves, batch.budget, self.window)

        return observed_fixed(batch, "greedy_gain", self.model.batch_success, solve)


def load(
    checkpoint: Path, window: int = 16, *, model_sha256: str | None = None
) -> GreedyGainPolicy:
    return GreedyGainPolicy(GreedyGainPredictor(checkpoint, model_sha256), window)


def prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol):
    if meta.get("forecast_protocol") != protocol(cfg):
        raise ValueError("GreedyGain task, generation or scoring protocol mismatch")
    window = positive(options.get("window", 16), "window")
    cap = cfg["workflow"]["reasoning_hard_cap"]
    if window != meta["interval"] or not window <= cap <= meta["hard_cap"]:
        raise ValueError("GreedyGain window or cap outside trained grid")
    if min(cfg["reasoning_budgets_per_query"]) < window:
        raise ValueError("need at least one window per request")
    return initial_options(cfg, meta, model_sha)
