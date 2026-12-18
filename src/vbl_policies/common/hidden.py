"""Offline extraction only. The online predictors never import a backbone."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from vbl.models import hidden_spec


def load_backbone(model_dir: Path, device: str | None = None):
    from transformers import AutoModel

    return (
        AutoModel.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16)
        .eval()
        .requires_grad_(False)
        .to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    )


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
    lengths = torch.tensor([len(s) for s in sequences], device=model.device)
    ids = pad_sequence(
        [torch.as_tensor(s, dtype=torch.long) for s in sequences], batch_first=True
    ).to(model.device)
    mask = torch.arange(ids.shape[1], device=model.device)[None, :] < lengths[:, None]
    outputs = model(input_ids=ids, attention_mask=mask.long(), use_cache=False)
    states = getattr(outputs, "last_hidden_state", None)
    if not isinstance(states, torch.Tensor) or states.shape != (*ids.shape, spec.width):
        raise ValueError("unexpected hidden state dimensions")
    row, position = torch.tensor(indices, device=states.device).unbind(1)
    selected = states[row, position].to(device="cpu", dtype=torch.bfloat16)
    if not torch.isfinite(selected).all():
        raise ValueError("nonfinite hidden states")
    return selected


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
