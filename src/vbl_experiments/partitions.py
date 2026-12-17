"""Explicit offline audit of dataset manifests. Never called by development runs."""

import argparse
from pathlib import Path

from .config import resolve
from .dataset import batches_for
from .manifest import DEFAULT, ROOT, read
from .protocol import training_identity
from .resources import add_paths, child, roots
from .training.sampling import questions


def check_unique(parts):
    ids = set()
    prompts = set()
    for name, batches in parts.items():
        for batch in batches:
            for sample in batch.samples:
                t = sample.task_input
                text = tuple(
                    sorted((k, " ".join(str(v).casefold().split())) for k, v in t.inputs.items())
                )
                if t.sample_id in ids or text in prompts:
                    raise ValueError(f"duplicate ID or input in {name}: {t.sample_id}")
                ids.add(t.sample_id)
                prompts.add(text)


def audit(path, paths):
    cfg = resolve(path, paths)
    ds = read(ROOT / "configs/datasets" / (cfg["dataset_id"] + ".json"))
    manifest = read(child(ROOT / "configs/datasets", ds["manifest"]))
    parts = {}
    for split in manifest["splits"]:
        spec = resolve(path, paths, split)["dataset"]
        parts[split] = batches_for(spec, cfg["batch_size"])
    check_unique(parts)
    index = {k: questions(parts[k]) for k in ("train", "validation")}
    ids = index["validation"]["ids"]
    cut = max(1, len(ids) * 4 // 7)
    identity = training_identity(index, dict(selection=ids[:cut], replay=ids[cut:]))
    if identity != cfg["training_identity"]:
        raise ValueError(f"review training_identity: {identity}")
    return {k: sum(len(b.inputs) for b in v) for k, v in parts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    add_paths(parser)
    args = parser.parse_args()
    print(audit(args.config, roots(vars(args))))
