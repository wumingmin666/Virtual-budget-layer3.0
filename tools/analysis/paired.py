from typing import Any

import numpy as np


def paired_delta(delta):
    # Resample whole 32-question batches, keeping all three seeds and both methods paired.
    starts = np.arange(0, delta.shape[1], 32)
    sizes = np.diff(np.append(starts, delta.shape[1]))
    blocks = np.add.reduceat(delta.sum(0), starts, axis=0)
    rng = np.random.default_rng(20261215)
    indices = rng.integers(len(blocks), size=(10000, len(blocks)))
    pct = 100 * blocks[indices].sum(1) / (sizes[indices].sum(1)[:, None] * len(delta))
    comparison: dict[str, Any] = {}
    for col, name in enumerate(("natural_eos", "correct")):
        comparison[name] = dict(
            delta_pp=float(100 * delta[:, :, col].mean()),
            interval_pp=np.percentile(pct[:, col], [2.5, 97.5]).tolist(),
            gained=int((delta[:, :, col] > 0).sum()),
            lost=int((delta[:, :, col] < 0).sum()),
            per_seed=delta[:, :, col].sum(1).tolist(),
        )
    comparison["changed_length"] = int((delta[:, :, 2] != 0).sum())
    comparison["correct_by_length"] = {}
    for sign, name in ((-1, "shorter"), (0, "same"), (1, "longer")):
        change = delta[:, :, 1][np.sign(delta[:, :, 2]) == sign]
        comparison["correct_by_length"][name] = dict(
            count=int(change.size), gained=int((change > 0).sum()), lost=int((change < 0).sum())
        )
    return comparison
