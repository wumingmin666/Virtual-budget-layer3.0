"""Bind forecasts to the prompt and generation distribution, independently of budget."""

import hashlib
import json


def protocol(cfg):
    fields = [
        cfg["task"],
        cfg["workflow"]["reasoning_sampling"],
        cfg["model"]["dtype"],
        cfg["model"]["backend"],
    ]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
