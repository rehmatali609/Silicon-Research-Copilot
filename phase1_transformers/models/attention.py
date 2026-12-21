"""Scaled dot-product attention and multi-head attention, written from scratch.

Shapes (B = batch, H = heads, T_q / T_k = query / key lengths, d_k = d_model / H):

    Q: (B, H, T_q, d_k)   K: (B, H, T_k, d_k)   V: (B, H, T_k, d_k)

    scores    = Q K^T / sqrt(d_k)                        -> (B, H, T_q, T_k)
    scores    = scores.masked_fill(mask == False, -inf)  # mask broadcastable to (B, 1|H, T_q, T_k)
    weights   = softmax(scores, dim=-1)                  -> rows sum to 1
    output    = weights V                                -> (B, H, T_q, d_k)

MultiHead(Q, K, V) = Concat(head_1..head_H) W_O,  head_i = Attn(Q W_Q^i, K W_K^i, V W_V^i)
(Vaswani et al., 2017). Masks use the convention True = "may attend".
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 mask: torch.Tensor | None = None,
                                 dropout: nn.Module | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    # A fully-masked row (e.g. a padded query position) gives NaN; zero it out.
    weights = torch.nan_to_num(weights, nan=0.0)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """Multi-head attention usable as self-attention or cross-attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model, self.n_heads, self.d_k = d_model, n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.last_attn: torch.Tensor | None = None   # kept for visualisation / tests

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape                                   # (B, T, d_model)
        return x.view(b, t, self.n_heads, self.d_k).transpose(1, 2)   # (B, H, T, d_k)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        q, k, v = self._split(self.w_q(x_q)), self._split(self.w_k(x_kv)), self._split(self.w_v(x_kv))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        self.last_attn = attn.detach()
        b, _, t, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(b, t, self.d_model)   # concat heads
        return self.w_o(out)
