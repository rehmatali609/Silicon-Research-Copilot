"""Attention masks. Convention: True = position may be attended to.

padding mask  (B, 1, 1, T_k): hides <pad> keys from every query.
causal mask   (1, 1, T, T):   lower-triangular; query i sees keys 0..i only,
                              which enforces autoregressive (no look-ahead) decoding.
decoder self-attention mask = padding_mask & causal_mask  -> (B, 1, T, T)
"""
from __future__ import annotations

import torch


def padding_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def causal_mask(t: int, device: torch.device | None = None) -> torch.Tensor:
    return torch.tril(torch.ones(t, t, dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


def decoder_self_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    return padding_mask(ids, pad_id) & causal_mask(ids.size(1), ids.device)
