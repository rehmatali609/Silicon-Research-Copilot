"""Transformer building blocks: FFN, encoder block, decoder block.

We use *pre-LayerNorm* residual blocks (x + Sublayer(LN(x))), which train more
stably than the original post-LN at small scale (Xiong et al., 2020):

    EncoderBlock:  x = x + MHA(LN(x), LN(x), pad_mask)
                   x = x + FFN(LN(x))
    DecoderBlock:  x = x + MHA(LN(x), LN(x), causal & pad mask)     # masked self-attn
                   x = x + MHA(LN(x), memory, src_pad_mask)          # cross-attn (enc-dec only)
                   x = x + FFN(LN(x))
    FFN(x) = W_2 dropout(GELU(W_1 x)),  W_1: d_model -> d_ff,  W_2: d_ff -> d_model
"""
from __future__ import annotations

import torch
import torch.nn as nn

from phase1_transformers.models.attention import MultiHeadAttention


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, mask))
        return x + self.drop(self.ffn(self.ln2(x)))


class DecoderBlock(nn.Module):
    """Decoder block; ``cross_attention=False`` gives a GPT-style block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1,
                 cross_attention: bool = True) -> None:
        super().__init__()
        self.ln1, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout) if cross_attention else None
        self.ln2 = nn.LayerNorm(d_model) if cross_attention else None
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, self_mask: torch.Tensor, memory: torch.Tensor | None = None,
                memory_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, self_mask))
        if self.cross_attn is not None:
            if memory is None:
                raise ValueError("cross-attention block needs encoder memory")
            x = x + self.drop(self.cross_attn(self.ln2(x), memory, memory_mask))
        return x + self.drop(self.ffn(self.ln3(x)))
