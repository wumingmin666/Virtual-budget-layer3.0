"""Round barriers and receding-horizon allocation from committed model states."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol

from vbl import Finish, PoolSnapshot, Reason
from vbl.control import PolicyContext, PolicyDecision
from vbl.models import FeatureBatch, FeatureRequest, FeatureRequirement

from ..preparation import PolicyBatch, PreparedPolicy
from .optimization import knapsack, rank_plan
from .scheduling import candidate_step, candidates, grants, positive


@dataclass(frozen=True)
class ForecastRow:
    """A planning value per window plus optional numeric diagnostics for the updated prefix."""

    curve: tuple[float, ...]
    components: Mapping[str, object] | None = None


class Forecast(Protocol):
    interval: int
    cap: int

    def predict(self, values: Any) -> Sequence[Sequence[float] | ForecastRow]: ...


class RollingPolicy:
    method_id: str
    needs_prompt = True

    def __init__(
        self,
        model: Forecast,
        quantum: int = 16,
        capacity: int = 32,
        *,
        allocation_step: int | None = None,
        cache_predictions: bool = True,
    ):
        self.feature_requirement = FeatureRequirement(
            ("prompt_end", "committed_prefix"), width=getattr(model, "width", None)
        )
        self.model = model
        self.quantum = positive(quantum, "quantum")
        self.capacity = positive(capacity, "capacity")
        self.interval = positive(model.interval, "interval")
        if quantum % self.interval or positive(model.cap, "cap") % self.interval:
            raise ValueError("incompatible predictor interval, cap or quantum")
        if type(cache_predictions) is not bool:
            raise ValueError("cache_predictions must be boolean")
        self.allocation_step = candidate_step(self.interval, allocation_step, model.cap)
        self.cache_predictions = cache_predictions

    def value_row(self, prediction: ForecastRow) -> ForecastRow:
        """Validate private outputs and convert to a value relative to no grant."""
        raise NotImplementedError

    def prepare(self, batch: PolicyBatch) -> PreparedPolicy:
        if (
            not batch.members
            or len(batch.caps) != len(batch.members)
            or any(not 0 < m.hard_cap <= self.model.cap or not m.prompt_ids for m in batch.members)
        ):
            raise ValueError(
                "rolling forecast requires prompt IDs and a cap within trained coverage"
            )
        return PreparedPolicy(_Session(batch, self), self.method_id)


class CumulativePolicy(RollingPolicy):
    """Completion events are cumulative, with zero probability at horizon zero."""

    def value_row(self, prediction: ForecastRow) -> ForecastRow:
        values = prediction.curve
        if (
            len(values) != self.model.cap // self.interval
            or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values)
            or any(x > y for x, y in zip(values, values[1:], strict=False))
        ):
            raise ValueError("invalid rolling CDF grid")
        return prediction


class _Session:
    def __init__(self, batch: PolicyBatch, config: RollingPolicy):
        self.config = config
        self.lengths = {m.query_id: len(m.prompt_ids) for m in batch.members}
        self.caps = batch.caps
        self.cache: dict[FeatureRequest, ForecastRow] = {}

    def _grid(self, s: PoolSnapshot) -> tuple[dict[str, int], dict[str, FeatureRequest]]:
        if s.closed or s.exhausted or any(q.in_flight or q.remaining for q in s.queries.values()):
            return {}, {}
        if tuple(self.lengths) != tuple(s.queries) or any(
            self.caps[k] != q.hard_cap for k, q in s.queries.items()
        ):
            raise ValueError("rolling query batch changed")
        ids, _ = candidates(s, self.config.capacity)
        limits = {k: min(s.unallocated, s.queries[k].hard_cap - s.queries[k].consumed) for k in ids}
        keys = {
            k: FeatureRequest(k, s.queries[k].consumed)
            for k, limit in limits.items()
            if limit >= self.config.allocation_step
        }
        return limits, keys

    def observations(self, context: PolicyContext) -> tuple[FeatureRequest, ...]:
        _, keys = self._grid(context.snapshot)
        return tuple(row for row in keys.values() if row not in self.cache)

    def _forecast(
        self, keys: dict[str, FeatureRequest], positions: dict[str, int], batch: FeatureBatch | None
    ) -> tuple[dict[str, ForecastRow], tuple[str, ...]]:
        cfg = self.config
        missing = tuple(row for row in keys.values() if row not in self.cache)
        full = {row: self.cache[row] for row in keys.values() if row in self.cache}
        if missing:
            if (
                batch is None
                or batch.rows != missing
                or batch.positions != tuple(positions[r.query_id] for r in missing)
            ):
                raise ValueError("missing or misaligned rolling observations")
            predictions = cfg.model.predict(batch.values)
            for row, prediction in zip(missing, predictions, strict=True):
                if not isinstance(prediction, ForecastRow):
                    prediction = ForecastRow(tuple(float(x) for x in prediction))
                full[row] = cfg.value_row(prediction)
        elif batch is not None:
            raise ValueError("unexpected rolling observations")
        # Forecasts depend only on the committed prefix, even if a proposal conflicts.
        if cfg.cache_predictions:
            self.cache = full
        return {k: full[row] for k, row in keys.items()}, tuple(row.query_id for row in missing)

    def decide(self, context: PolicyContext) -> PolicyDecision:
        s = context.snapshot
        limits, keys = self._grid(s)
        if not limits:
            return PolicyDecision()
        cfg = self.config
        step = cfg.interval
        expected = {k: s.queries[k].consumed for k in limits}
        positions = {k: self.lengths[k] + expected[k] - 1 for k in keys}
        start = perf_counter()
        rows, updated = self._forecast(keys, positions, context.features)
        forecasts = {k: row.curve for k, row in rows.items()}
        predicted = perf_counter()
        curves = {
            k: {
                0: 0.0,
                **{
                    h: forecasts[k][h // step - 1]
                    for h in range(cfg.allocation_step, limits[k] + 1, cfg.allocation_step)
                },
            }
            for k in limits
        }
        plan = knapsack(curves, s.unallocated)
        ranked = rank_plan(curves, plan)
        ops = grants(s, ranked, cfg.capacity, cfg.quantum, plan)
        diagnostics = dict(
            free=s.unallocated,
            candidates=len(limits),
            slots=cfg.capacity,
            positions=positions,
            updated=updated,
            prediction_rows=len(updated),
            prediction_calls=int(bool(updated)),
            curves=forecasts,
            interval=step,
            allocation_step=cfg.allocation_step,
            limits=limits,
            planned=plan,
            selected=tuple(op.query_id for op in ops),
            grants={op.query_id: op.amount for op in ops},
            prediction_seconds=predicted - start if updated else 0.0,
            solve_seconds=perf_counter() - predicted,
        )
        components = {k: rows[k].components for k in updated if rows[k].components is not None}
        if components:
            diagnostics["components"] = components
        if ops:
            return PolicyDecision(ops, diagnostics, expected)
        diagnostics["stop"] = "no_positive_gain" if keys else "below_grid"
        return PolicyDecision(
            tuple(Finish(k, Reason.POLICY) for k in limits), diagnostics, expected
        )
