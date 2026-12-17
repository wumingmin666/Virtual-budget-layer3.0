"""Replan using the current probability of a valid, correct natural completion."""

from vbl.models import LAST_HIDDEN

from ..common.rolling import CumulativePolicy, Forecast


class LiveCorrectPolicy(CumulativePolicy):
    method_id = "live_correct"
    feature_source = {"provider": "vllm_v1", "boundary": "committed_prefix", "feature": LAST_HIDDEN}

    def __init__(
        self,
        model: Forecast,
        quantum: int = 16,
        capacity: int = 8,
        *,
        cache_predictions: bool = True,
    ):
        super().__init__(model, quantum, capacity, cache_predictions=cache_predictions)
