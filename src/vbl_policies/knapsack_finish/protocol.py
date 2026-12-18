import hashlib
import json

from vbl.models import LAST_HIDDEN

FEATURE = LAST_HIDDEN


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def protocol(cfg):
    """Budgets, scheduling and the answer stage don't change the initial forecast."""
    return fingerprint(
        {
            "method": "knapsack_finish",
            "task": {k: cfg["task"].get(k) for k in ("template", "policy", "system_prompt")},
            "reasoning_sampling": cfg["workflow"]["reasoning_sampling"],
            "dtype": cfg["model"]["dtype"],
            "backend": cfg["model"]["backend"],
        }
    )
