from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "experiments/gsm8k/qwen2.5-1.5b-instruct/fixed/run.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_files(model_dir):
    """Fingerprint weights, tokenizer and generation configuration without loading a model."""
    required = {"config.json", "tokenizer_config.json"}
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        weights = set(read(index)["weight_map"].values())
    else:
        weights = {p.name for p in model_dir.glob("*.safetensors")} | {
            p.name for p in model_dir.glob("*.bin")
        }
    files = {p.name for p in model_dir.iterdir() if p.is_file()}
    if (
        not weights
        or not (weights | required) <= files
        or not files & {"tokenizer.json", "tokenizer.model", "vocab.json"}
    ):
        raise ValueError(f"missing model, weight shards or tokenizer: {model_dir}")
    return {
        p.name: digest(p)
        for p in sorted(model_dir.iterdir())
        if p.is_file() and p.suffix in (".json", ".safetensors", ".txt", ".model", ".jinja", ".bin")
    }


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def identity(cfg):
    """Separate physical placement from experimental identity."""
    stable = dict(cfg)
    for key in ("dataset", "model"):
        if isinstance(stable.get(key), dict):
            stable[key] = {k: v for k, v in cfg[key].items() if k != "path"}
    return fingerprint(stable)


def comparison_identity(manifest):
    """Compare shared conditions across runs without paths or method parameters."""
    public = {k: v for k, v in manifest["setting"].items() if k not in ("methods", "setting_id")}
    return fingerprint(
        dict(
            common=identity(public),
            **{
                k: manifest.get(k)
                for k in ("sample_order", "dependencies", "model_files", "sources", "vllm_source")
            },
        )
    )
