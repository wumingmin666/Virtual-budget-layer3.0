from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
    from vbl.models.metadata import require_generation

    config = model_dir / "config.json"
    if not config.is_file():
        raise ValueError(f"missing model config: {model_dir}")
    require_generation(read(config))
    files = {p.name: p for p in model_dir.iterdir() if p.is_file()}
    indexes = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
    for index in indexes:
        if index in files:
            mapping = read(files[index]).get("weight_map")
            if (
                not isinstance(mapping, dict)
                or not mapping
                or any(
                    not isinstance(name, str)
                    or name not in files
                    or not name.endswith((".bin", ".safetensors"))
                    for name in mapping.values()
                )
            ):
                raise ValueError(f"missing model weight shards: {index}")
    tokenizers = {
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "vocab.txt",
        "spiece.model",
        "sentencepiece.bpe.model",
    }
    if not any(n.endswith((".safetensors", ".bin")) for n in files) or not (
        tokenizers.intersection(files) or any(n.endswith(".tiktoken") for n in files)
    ):
        raise ValueError(f"missing model, weight shards or tokenizer: {model_dir}")
    for template in (model_dir / "chat_templates").glob("*.jinja"):
        if template.is_file():
            files[template.relative_to(model_dir).as_posix()] = template
    suffixes = (".json", ".safetensors", ".txt", ".model", ".jinja", ".bin", ".tiktoken")
    return {name: digest(path) for name, path in sorted(files.items()) if path.suffix in suffixes}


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
