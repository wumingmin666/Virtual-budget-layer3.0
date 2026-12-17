"""Model files are bound separately. The entire answer path affects success labels."""

import hashlib
import json

SCHEMA = "prefix_gain_v1"


def protocol(cfg):
    workflow = dict(cfg["workflow"])
    workflow.pop("reasoning_hard_cap")
    values = dict(
        method="live_gain",
        task=cfg["task"],
        evaluation=cfg["evaluation"],
        workflow=workflow,
        backend=cfg["model"]["backend"],
        dtype=cfg["model"]["dtype"],
    )
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
