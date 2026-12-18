"""Replan using the net gain over stopping immediately."""

from ..common.numeric import check_vector
from ..common.rolling import Forecast, ForecastRow, RollingPolicy


class LiveGainPolicy(RollingPolicy):
    method_id = "live_gain"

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

    def value_row(self, prediction: ForecastRow) -> ForecastRow:
        endpoints = prediction.curve
        check_vector(endpoints, self.model.cap // self.interval + 1)
        gains = tuple(p - endpoints[0] for p in endpoints[1:])
        return ForecastRow(gains, {"probabilities": endpoints})
