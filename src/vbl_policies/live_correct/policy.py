"""Replan using the current probability of a valid, correct natural completion."""

from ..common.rolling import CumulativePolicy, Forecast


class LiveCorrectPolicy(CumulativePolicy):
    method_id = "live_correct"

    def __init__(
        self,
        model: Forecast,
        quantum: int = 16,
        capacity: int = 8,
        *,
        allocation_step: int | None = None,
        cache_predictions: bool = True,
    ):
        super().__init__(
            model,
            quantum,
            capacity,
            allocation_step=allocation_step,
            cache_predictions=cache_predictions,
        )
