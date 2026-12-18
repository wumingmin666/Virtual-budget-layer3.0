"""Read an owner-bound rolling head without importing a training package or a backbone."""

import hashlib
import json

from vbl.models import LAST_HIDDEN

from .feature_identity import verified_feature
from .scheduling import positive


def read_weights(path, model_sha256, *, owner, name, schema):
    record = json.loads(path.read_text())
    meta, spec = record["metadata"], record["model"]
    if meta.get("method_id") != owner or spec.get("owner") != owner:
        raise ValueError(f"wrong predictor owner for {name}")
    if (
        spec.get("schema") != schema
        or spec.get("feature") != LAST_HIDDEN
        or meta.get("representation") != LAST_HIDDEN
    ):
        raise ValueError(f"incompatible {name} schema or feature")
    if not model_sha256 or meta.get("model_sha256") != model_sha256:
        raise ValueError(f"{name} model fingerprint mismatch")
    interval = positive(meta["interval"], "interval")
    cap = positive(meta["hard_cap"], "hard_cap")
    width = positive(spec["width"], "width")
    verified_feature(meta, width)
    if cap % interval or spec["weights"] != "head.safetensors":
        raise ValueError(f"invalid {name} grid or checkpoint")
    payload = (path.parent / spec["weights"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError(f"{name} weights changed")
    return interval, cap, width, spec["network"], payload
