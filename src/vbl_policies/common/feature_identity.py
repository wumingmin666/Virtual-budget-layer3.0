"""Model-independent validation for private features and published predictor heads."""

from vbl.models import FeatureSpec


def verified_feature(meta, width=None) -> FeatureSpec:
    record = meta.get("feature_spec")
    if not isinstance(record, dict) or type(record.get("width")) is not int:
        raise ValueError("missing or invalid feature_spec, retrain this predictor")
    if record["width"] < 1 or (
        width is not None and (type(width) is not int or width != record["width"])
    ):
        raise ValueError("incompatible predictor feature width")
    spec = FeatureSpec(record["width"])
    if record != spec.identity():
        raise ValueError("incompatible feature protocol or precision")
    return spec
