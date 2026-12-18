"""Cross-window net gains, planned once at the registered prompt boundary."""

from __future__ import annotations

from collections.abc import Mapping

from ..common.initial import initial_requirement, observed_fixed, validate_batch
from ..common.numeric import check_vector
from ..common.scheduling import candidate_step, positive
from ..preparation import PolicyBatch, PreparedPolicy
from .predictor import GreedyGainPredictor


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


def _step(interval, cap, window, allocation_step):
    if window is not None and allocation_step is not None:
        raise ValueError("choose allocation_step or legacy window")
    return candidate_step(interval, allocation_step if window is None else window, cap)


class GreedyGainPolicy:
    needs_prompt = True

    def __init__(
        self,
        model: GreedyGainPredictor,
        window: int | None = None,
        allocation_step: int | None = None,
    ):
        self.feature_requirement = initial_requirement(model)
        self.model = model
        self.window = _step(model.interval, model.cap, window, allocation_step)

    def prepare(self, batch: PolicyBatch) -> PreparedPolicy:
        validate_batch(batch, self.model.cap, self.window)
        if batch.budget < len(batch.members) * self.window:
            raise ValueError("insufficient initial budget for GreedyGain")

        def solve(predictions: list[tuple[float, ...]]) -> dict[str, int]:
            curves = {
                m.query_id: v[
                    : 1 + m.hard_cap // self.model.interval : self.window // self.model.interval
                ]
                for m, v in zip(batch.members, predictions, strict=True)
            }
            return allocate(curves, batch.budget, self.window)

        return observed_fixed(batch, "greedy_gain", self.model.batch_success, solve)
