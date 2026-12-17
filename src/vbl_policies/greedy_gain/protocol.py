"""Model files are bound separately. The entire answer path affects success labels."""

import hashlib
import json

FEATURE = "post_norm_last_valid_bf16_v1"


def protocol(cfg):
    workflow = dict(cfg["workflow"])
    workflow.pop("reasoning_hard_cap")
    values = dict(
        method="greedy_gain",
        task=cfg["task"],
        evaluation=cfg["evaluation"],
        workflow=workflow,
        backend=cfg["model"]["backend"],
        dtype=cfg["model"]["dtype"],
    )
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
