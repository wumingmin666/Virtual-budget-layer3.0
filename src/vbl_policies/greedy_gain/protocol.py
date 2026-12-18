"""Model files are bound separately. The entire answer path affects success labels."""

import hashlib
import json

from vbl.models import LAST_HIDDEN

FEATURE = LAST_HIDDEN


def protocol(cfg):
    workflow = dict(cfg["workflow"])
    workflow.pop("reasoning_hard_cap")
    values = dict(
        method="greedy_gain",
        task=cfg["task"],
        evaluation=cfg["evaluation"],
        workflow=workflow,
        output_protocol=cfg["model"].get("output_protocol", {"mode": "plain"}),
        backend=cfg["model"]["backend"],
        dtype=cfg["model"]["dtype"],
    )
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
