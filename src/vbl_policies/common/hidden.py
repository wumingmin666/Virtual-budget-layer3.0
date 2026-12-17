"""Extract the final valid prompt position from a caller-owned frozen backbone."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn


@torch.inference_mode()
def last_hidden(model: Any, prompts: Sequence[Sequence[int]]) -> torch.Tensor:
    if not prompts or any(not p for p in prompts):
        raise ValueError("missing prompt IDs")
    lengths = torch.tensor([len(p) for p in prompts], device=model.device)
    ids = nn.utils.rnn.pad_sequence(
        [torch.as_tensor(p, dtype=torch.long) for p in prompts], batch_first=True
    ).to(model.device)
    mask = torch.arange(ids.shape[1], device=model.device)[None, :] < lengths[:, None]
    # Qwen2Model.last_hidden_state is post-RMSNorm, before the LM projection.
    states = model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
    selected = states[torch.arange(len(prompts), device=model.device), lengths - 1]
    if selected.shape != (len(prompts), model.config.hidden_size):
        raise ValueError("unexpected hidden state dimensions")
    return selected.to(device="cpu", dtype=torch.bfloat16)
