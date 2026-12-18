import hashlib
import json

FEATURE = "post_norm_last_valid_bf16_v1"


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
