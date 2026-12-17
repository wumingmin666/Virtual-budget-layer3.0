"""Offline extraction for this method’s training and feature comparison only."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from ...common.hidden import last_hidden


class PromptEncoder:
    """Read exact rendered IDs. Load the backbone lazily, outside VBL."""

    def __init__(self, model_dir: Path, model_sha256: str, device: str | None = None):
        self.model_dir = model_dir
        self.model_sha256 = model_sha256
        self.device = device
        self._model: Any = None

    def __call__(self, prompts: Sequence[Sequence[int]]) -> torch.Tensor:
        if self._model is None:
            from transformers import AutoModel

            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = (
                AutoModel.from_pretrained(
                    self.model_dir, local_files_only=True, dtype=torch.bfloat16
                )
                .eval()
                .requires_grad_(False)
                .to(device)
            )
        return last_hidden(self._model, prompts)
