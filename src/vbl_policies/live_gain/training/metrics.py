"""Paired held-out diagnostics at a fixed prefix age and additional horizon."""

import torch

from .labels import gain_terms, losses, masked_mean


@torch.inference_mode()
def evaluate(net, data, cap, step, batch_size, *, training=None):
    net.eval()
    logits = torch.cat([net(chunk.float()) for chunk in data.states.split(batch_size)])
    y = data.targets
    bce, gain = losses(logits, y)
    report: dict[str, object] = dict(bce=float(bce), gain_mse=float(gain))
    if training is None:
        return report
    p = logits.sigmoid()
    _, short, long, valid = gain_terms(p, y)
    report.update(
        stop_brier=float((p[:, 0] - y[:, 0]).square().mean()),
        future_brier=float(masked_mean((p[:, 1:] - y[:, 1:]).square(), y[:, 1:] >= 0).mean()),
        short_mse=float(short.mean()),
        long_mse=float(long[valid].mean()) if valid.any() else None,
    )
    baseline = torch.zeros_like(p)
    complete = True
    groups = []
    for age in data.age.unique().tolist():
        mask = data.age == age
        ref = training.targets[training.age == age]
        if len(ref):
            baseline[mask] = ref.mean(0)
        else:
            complete = False
        pred, obs = p[mask], y[mask]
        for j in range(1, (cap - age) // step + 1):
            estimated = pred[:, j] - pred[:, 0]
            actual = obs[:, j] - obs[:, 0]
            ranked = estimated.argsort(descending=True, stable=True)
            top = ranked[: (len(ranked) + 3) // 4]
            groups.append(
                dict(
                    age=age,
                    horizon=j * step,
                    count=len(ranked),
                    stop_predicted=float(pred[:, 0].mean()),
                    stop_observed=float(obs[:, 0].mean()),
                    predicted=float(estimated.mean()),
                    observed=float(actual.mean()),
                    bias=float((estimated - actual).mean()),
                    mse=float((estimated - actual).square().mean()),
                    sign_agreement=float((estimated.sign() == actual.sign()).float().mean()),
                    up=int((actual > 0).sum()),
                    down=int((actual < 0).sum()),
                    same=int((actual == 0).sum()),
                    top_gain_lift=float(actual[top].mean() - actual.mean()),
                )
            )
    report["age_only_gain_mse"] = float(gain_terms(baseline, y)[0].mean()) if complete else None
    report["by_age_horizon"] = groups
    return report
