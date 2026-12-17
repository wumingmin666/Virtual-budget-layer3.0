"""Deterministic exact multiple-choice knapsack in integer token units."""

from __future__ import annotations

import math
from collections.abc import Mapping


def knapsack(curves: Mapping[str, Mapping[int, float]], budget: int) -> dict[str, int]:
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid budget")
    states: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for curve in curves.values():
        if curve.get(0) != 0 or any(
            type(h) is not int or h < 0 or not math.isfinite(v) for h, v in curve.items()
        ):
            raise ValueError("need a finite curve including (0, 0)")
        # A greater cost with no improvement can never win.
        options = []
        best = -math.inf
        for h, v in sorted(curve.items()):
            if h <= budget and v > best:
                options.append((h, v))
                best = v
        next_states: dict[int, tuple[float, tuple[int, ...]]] = {}
        for spent, (score, choices) in states.items():
            for h, v in options:
                cost = spent + h
                if cost > budget:
                    break
                old = next_states.get(cost)
                value = score + v
                if old is None or value > old[0] or (value == old[0] and (*choices, h) > old[1]):
                    next_states[cost] = (value, (*choices, h))
        states = next_states
    winner = max(states, key=lambda cost: (states[cost][0], -cost))
    return dict(zip(curves, states[winner][1], strict=True))


def rank_plan(curves: Mapping[str, Mapping[int, float]], plan: Mapping[str, int]) -> list[str]:
    return sorted((k for k in curves if plan[k] > 0), key=lambda k: (-curves[k][plan[k]], plan[k]))


def completion_curve(
    values: tuple[float, ...], interval: int, age: int, limit: int
) -> dict[int, float]:
    """End-of-bin step CDF. Values beyond the trained support are rejected."""
    if age + limit > len(values) * interval:
        raise ValueError("predictor coverage exceeded")
    start = age // interval
    prior = values[start - 1] if start else 0.0
    survival = 1 - prior
    if survival < 1e-8:
        return {0: 0.0}
    return {
        0: 0.0,
        **{
            i * interval - age: (values[i - 1] - prior) / survival
            for i in range(start + 1, (age + limit) // interval + 1)
        },
    }
