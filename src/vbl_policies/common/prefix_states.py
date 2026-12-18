"""Offline causal extraction. The online predictor never imports Transformers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.utils.rnn import pad_sequence

from vbl.models import LAST_HIDDEN


@dataclass
class Prefixes:
    states: torch.Tensor
    age: torch.Tensor
    remaining: torch.Tensor
    eos: torch.Tensor


def examples(rows, meta):
    cap, step = meta["hard_cap"], meta["interval"]
    paths = []
    lengths = []
    events = []
    seeds = set()
    for row in rows:
        if not row["prompt"] or len(row["draws"]) != meta["samples_per_question"]:
            raise ValueError("invalid prefix trajectory group")
        for draw in row["draws"]:
            n = len(draw["tokens"])
            if (
                type(draw["eos"]) is not bool
                or not 0 < n <= cap
                or n != draw["length"]
                or (not draw["eos"] and n != cap)
                or draw["seed"] in seeds
            ):
                raise ValueError("invalid or incomplete prefix trajectory")
            paths.append((row["prompt"], draw["tokens"]))
            lengths.append(n)
            events.append(draw["eos"])
            seeds.add(draw["seed"])
    lengths_t = torch.tensor(lengths)
    grid = torch.arange(0, cap, step)
    source, window = torch.where(grid[None, :] < lengths_t[:, None])
    age = grid[window]
    return paths, age, lengths_t[source] - age, torch.tensor(events)[source]


@torch.inference_mode()
def boundaries(model, paths, step):
    """Flatten in trajectory-major order. Never include a terminal or unobserved state."""
    ids = [torch.tensor([*p, *t], dtype=torch.long) for p, t in paths]
    lengths = torch.tensor([len(x) for x in ids], device=model.device)
    tokens = pad_sequence(ids, batch_first=True).to(model.device)
    mask = torch.arange(tokens.shape[1], device=model.device)[None, :] < lengths[:, None]
    hidden = model(input_ids=tokens, attention_mask=mask.long(), use_cache=False).last_hidden_state
    indices = [
        (i, len(p) + a - 1) for i, (p, t) in enumerate(paths) for a in range(0, len(t), step)
    ]
    row, position = torch.tensor(indices, device=hidden.device).unbind(1)
    return hidden[row, position].to(device="cpu", dtype=torch.bfloat16)


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def extract_groups(groups, meta, model_dir, folder, batch_size, *, readonly=False):
    model = None
    result = {}
    width = json.loads((model_dir / "config.json").read_text())["hidden_size"]
    meta["cache_sha256"] = {}
    for split, rows in groups.items():
        paths, age, remaining, eos = examples(rows, meta)
        key = [
            LAST_HIDDEN,
            meta["model_sha256"],
            meta["source_sha256"],
            split,
            meta["interval"],
            width,
        ]
        name = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        path = folder / f"{split}-{name}.bf16"
        marker = path.with_suffix(".sha256")
        if readonly and not marker.is_file():
            raise ValueError("missing prefix cache checksum")
        if not marker.exists():
            if model is None:
                from transformers import AutoModel

                model = (
                    AutoModel.from_pretrained(
                        model_dir, local_files_only=True, dtype=torch.bfloat16
                    )
                    .eval()
                    .requires_grad_(False)
                    .to("cuda" if torch.cuda.is_available() else "cpu")
                )
            # Stream BF16 rows directly to disk. No full-corpus FP32 or GPU copy.
            with TemporaryDirectory(dir=folder) as tmp:
                buffer = Path(tmp) / "states.bf16"
                with buffer.open("wb") as stream:
                    for i in range(0, len(paths), batch_size):
                        states = boundaries(model, paths[i : i + batch_size], meta["interval"])
                        if states.shape[1] != width or not torch.isfinite(states).all():
                            raise ValueError("invalid prefix hidden states")
                        stream.write(states.contiguous().view(torch.uint8).numpy().tobytes())
                buffer.replace(path)
                checksum = digest(path)
                label = Path(tmp) / "checksum"
                label.write_text(checksum)
                label.replace(marker)
        else:
            checksum = digest(path)
        if checksum != marker.read_text() or path.stat().st_size != 2 * len(age) * width:
            raise ValueError("prefix feature cache checksum or size mismatch")
        meta["cache_sha256"][split] = checksum
        tensor = torch.from_file(str(path), size=len(age) * width, dtype=torch.bfloat16)
        result[split] = Prefixes(tensor.view(-1, width), age, remaining, eos)
    return result


def private_prefixes(groups, context):
    """Grid and draw selection are private even when the underlying tokens coincide."""
    meta = context.meta
    key = dict(
        feature=LAST_HIDDEN,
        grid=[meta["hard_cap"], meta["interval"]],
        draws=meta["samples_per_question"],
        model=meta["model_sha256"],
        order={s: [r["sample_id"] for r in rows] for s, rows in groups.items()},
    )
    with context.prefix_cache(key) as (folder, hit):
        data = extract_groups(
            groups, meta, context.model_dir, folder, context.batch_size, readonly=hit
        )
    meta["prefix_counts"] = {k: len(v.states) for k, v in data.items()}
    meta["feature_sequences"] = (
        sum(len(rows) for rows in groups.values()) * meta["samples_per_question"]
    )
    meta["forward_sequences"] = 0 if hit else meta["feature_sequences"]
    return data
