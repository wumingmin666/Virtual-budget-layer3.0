"""Paired transitions between two fixed allocations."""

from ...common.endpoints import outcomes

__all__ = ["outcomes", "transitions"]


def transitions(values, start, end):
    diff = values[:, :, end] - values[:, :, start]
    return {
        "up": int((diff > 0).sum()),
        "down": int((diff < 0).sum()),
        "same": int((diff == 0).sum()),
    }
