"""Only the natural output and its scoring rule determine the training target."""

import hashlib
import json

SCHEMA = "natural_correct_v1"


def protocol(cfg):
    fields = dict(
        method="live_correct",
        target=SCHEMA,
        task={k: v for k, v in cfg["task"].items() if k != "instruction"},
        evaluation=cfg["evaluation"],
        reasoning_sampling=cfg["workflow"]["reasoning_sampling"],
        dtype=cfg["model"]["dtype"],
        output_protocol=cfg["model"].get("output_protocol", {"mode": "plain"}),
        backend=cfg["model"]["backend"],
    )
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
