"""Offline extraction only. The online predictors never import a backbone."""

from __future__ import annotations

import gc
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from vbl.models import hidden_spec

_LOW_VRAM_BYTES = 30 * (1024**3)
_LOW_VRAM_TOKEN_LIMIT = 4096


def _release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _hidden_token_limit(device: Any) -> int | None:
    raw = os.environ.get("VBL_HIDDEN_MAX_TOKENS", "").strip()
    if raw:
        limit = int(raw)
        if limit < 0:
            raise ValueError("VBL_HIDDEN_MAX_TOKENS must be nonnegative")
        return limit or None
    if isinstance(device, str):
        device = torch.device(device)
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(device).total_memory
        if total < _LOW_VRAM_BYTES:
            return _LOW_VRAM_TOKEN_LIMIT
    return None


def load_backbone(model_dir: Path, device: str | None = None):
    from transformers import AutoModel

    _release_cuda_cache()
    return (
        AutoModel.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16)
        .eval()
        .requires_grad_(False)
        .to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    )


def _hidden_rows_batch(
    model: Any,
    sequences: Sequence[Sequence[int]],
    indices: Sequence[tuple[int, int]],
    width: int,
) -> torch.Tensor:
    lengths = torch.tensor([len(s) for s in sequences], device=model.device)
    ids = pad_sequence(
        [torch.as_tensor(s, dtype=torch.long) for s in sequences], batch_first=True
    ).to(model.device)
    mask = torch.arange(ids.shape[1], device=model.device)[None, :] < lengths[:, None]
    outputs = model(input_ids=ids, attention_mask=mask.long(), use_cache=False)
    states = getattr(outputs, "last_hidden_state", None)
    if not isinstance(states, torch.Tensor) or states.shape != (*ids.shape, width):
        raise ValueError("unexpected hidden state dimensions")
    row, position = torch.tensor(indices, device=states.device).unbind(1)
    selected = states[row, position].to(device="cpu", dtype=torch.bfloat16)
    if not torch.isfinite(selected).all():
        raise ValueError("nonfinite hidden states")
    return selected


@torch.inference_mode()
def hidden_rows(
    model: Any, sequences: Sequence[Sequence[int]], indices: Sequence[tuple[int, int]]
) -> torch.Tensor:
    """Read post-normalization rows by (sequence, zero-based valid position)."""
    if not sequences or any(not s for s in sequences):
        raise ValueError("missing prompt IDs")
    if not indices or any(
        not 0 <= i < len(sequences) or not 0 <= pos < len(sequences[i]) for i, pos in indices
    ):
        raise ValueError("invalid hidden state position")
    spec = hidden_spec(model.config)
    limit = _hidden_token_limit(getattr(model, "device", None))
    max_len = max(len(s) for s in sequences)
    if limit is None or len(sequences) <= 1 or len(sequences) * max_len <= limit:
        return _hidden_rows_batch(model, sequences, indices, spec.width)

    by_seq: dict[int, list[tuple[int, int]]] = {}
    for out_pos, (seq_idx, tok_pos) in enumerate(indices):
        by_seq.setdefault(seq_idx, []).append((out_pos, tok_pos))

    ordered_seqs = sorted(by_seq, key=lambda idx: len(sequences[idx]))
    chunks: list[list[int]] = []
    current: list[int] = []
    cur_max = 0
    for seq_idx in ordered_seqs:
        seq_len = len(sequences[seq_idx])
        next_max = max(cur_max, seq_len)
        if current and (len(current) + 1) * next_max > limit:
            chunks.append(current)
            current = [seq_idx]
            cur_max = seq_len
        else:
            current.append(seq_idx)
            cur_max = next_max
    if current:
        chunks.append(current)

    result = torch.empty((len(indices), spec.width), dtype=torch.bfloat16)
    for chunk in chunks:
        sub_seqs = [sequences[seq_idx] for seq_idx in chunk]
        sub_indices: list[tuple[int, int]] = []
        out_positions: list[int] = []
        for local_i, seq_idx in enumerate(chunk):
            for out_pos, tok_pos in by_seq[seq_idx]:
                sub_indices.append((local_i, tok_pos))
                out_positions.append(out_pos)
        sub_rows = _hidden_rows_batch(model, sub_seqs, sub_indices, spec.width)
        result[torch.tensor(out_positions, dtype=torch.long)] = sub_rows
    return result


def last_hidden(model: Any, prompts: Sequence[Sequence[int]]) -> torch.Tensor:
    return hidden_rows(model, prompts, [(i, len(p) - 1) for i, p in enumerate(prompts)])


class PromptEncoder:
    """A lazy, frozen model instance scoped to one private preparation."""

    def __init__(self, model_dir: Path, device: str | None = None):
        self.model_dir = model_dir
        self.device = device
        self._model: Any = None

    def __call__(self, prompts: Sequence[Sequence[int]]) -> torch.Tensor:
        if self._model is None:
            self._model = load_backbone(self.model_dir, self.device)
        return last_hidden(self._model, prompts)
