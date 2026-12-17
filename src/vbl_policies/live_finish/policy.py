"""Replan natural completion from the latest committed state."""

from ..common.rolling import CumulativePolicy


class LiveFinishPolicy(CumulativePolicy):
    method_id = "live_finish"
