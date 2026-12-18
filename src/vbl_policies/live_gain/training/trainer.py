"""Choose a private gain head and fit a separate BCE-only diagnostic control."""

import math

from vbl.models import LAST_HIDDEN

from ...common.prefix_fit import select_head
from ..predictor.model import head
from ..protocol import SCHEMA
from .labels import losses
from .metrics import evaluate


def train(target, data, meta):
    params = meta["fit"]["training"]
    weight = params["gain_weight"]
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("LiveGain requires a positive finite gain weight")

    def fit(folder, coefficient):
        def objective(logits, training, index, step):
            bce, gain = losses(logits, training.targets[index])
            return bce + coefficient * gain

        winner, weights, report = select_head(
            folder, data, meta, head, objective, evaluate, criteria=("gain_mse", "bce")
        )
        report["gain_weight"] = coefficient
        report["calibration"] = evaluate(
            winner,
            data["selection"],
            meta["hard_cap"],
            meta["interval"],
            params["batch_size"],
            training=data["train"],
        )
        return weights, report

    weights, report = fit(target, weight)
    control = target / "bce_only"
    control.mkdir()
    reference, diagnostics = fit(control, 0.0)
    # Replay needs the training-only baseline, never the held-out outcomes.
    training = data["train"]
    cap, step = meta["hard_cap"], meta["interval"]
    report["age_baseline"] = []
    for age in range(0, cap, step):
        y = training.targets[training.age == age, : (cap - age) // step + 1]
        report["age_baseline"].append(y.double().mean(0).tolist() if len(y) else None)
    report["bce_only"] = dict(**diagnostics, sha256=reference["sha256"])
    return dict(owner="live_gain", schema=SCHEMA, feature=LAST_HIDDEN, **weights), report
