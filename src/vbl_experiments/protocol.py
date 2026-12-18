"""Dataset and publication checks independent of any one prediction head."""

from .manifest import digest, fingerprint, read
from .resources import component
from .trajectories import SCHEMA

EDITION = "vbl-study-1"


def partition(index):
    ids = index["validation"]["ids"]
    cut = max(1, len(ids) * 4 // 7)
    if len(ids) < 2:
        raise ValueError("need separate selection and replay questions")
    return dict(selection=ids[:cut], replay=ids[cut:])


def validate_partition(index, split):
    if split != partition(index):
        raise ValueError("selection/replay partition mismatch")


def require_source(meta):
    sha = meta.get("source_sha256")
    if (
        meta.get("source_schema") != SCHEMA
        or not isinstance(sha, str)
        or len(sha) != 64
        or any(c not in "0123456789abcdef" for c in sha)
    ):
        raise ValueError(
            "need a predictor trained from shared trajectories; "
            "collect with the experiment collect.json and retrain to a new version"
        )
    return component(meta.get("source_version"))


def validate_predictor(cfg, meta, checkpoint, version):
    require_source(meta)
    if (
        meta.get("edition") != EDITION
        or meta.get("predictor_version") != version
        or meta.get("dataset_id") != cfg["dataset_id"]
        or meta.get("dataset_version") != cfg["dataset"]["version"]
        or meta.get("model_id") != cfg["model_id"]
        or type(meta.get("smoke")) is not bool
    ):
        raise ValueError("incompatible predictor publication")
    if cfg["dataset"]["split"] == "test" and meta["smoke"]:
        raise ValueError("trial predictor cannot serve a formal run")
    if not meta["smoke"]:
        expected = {
            "train_count",
            "validation_count",
            "dataset_sha256",
            "validation_sha256",
            "partition_sha256",
        }
        if set(cfg.get("training_identity") or {}) != expected:
            raise ValueError("missing frozen training identity")
        for field, value in cfg["training_identity"].items():
            actual = (
                fingerprint(meta["partition"]) if field == "partition_sha256" else meta.get(field)
            )
            if actual != value:
                raise ValueError(f"wrong training identity: {field}")
    receipt = read(checkpoint.parent / "publication.json")
    if receipt != publication(checkpoint.parent):
        raise ValueError("predictor files changed")


def publication(folder):
    files = [folder / "predictor.json", folder / "training_config.json", folder / "selection.json"]
    heads = sorted(folder.rglob("*.safetensors"))
    if not heads:
        raise ValueError("missing predictor weights")
    return {str(p.relative_to(folder)): digest(p) for p in files + heads}


def training_identity(index, partition):
    validate_partition(index, partition)
    return dict(
        train_count=len(index["train"]["ids"]),
        validation_count=len(index["validation"]["ids"]),
        dataset_sha256=index["train"]["dataset_sha256"],
        validation_sha256=index["validation"]["dataset_sha256"],
        partition_sha256=fingerprint(partition),
    )


def batch_identity(batches):
    return fingerprint(
        [[r.key.dataset_id, r.key.split, r.key.sample_id] for b in batches for r in b.references]
    )
