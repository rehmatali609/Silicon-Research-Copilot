"""Encoder-only (BERT-style) Transformer for sequence classification.

ids (B, T) -> TokenEmbedding + sinusoidal PE -> N x EncoderBlock(pad mask)
-> final LayerNorm -> hidden states (B, T, d) -> <cls> vector h[:, 0] -> Linear -> logits (B, C)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from phase1_transformers.models.layers import EncoderBlock
from phase1_transformers.models.masks import padding_mask
from phase1_transformers.models.positional import SinusoidalPositionalEncoding, TokenEmbedding, init_weights


class TransformerEncoder(nn.Module):
    """Reusable encoder stack (also used inside the encoder-decoder model)."""

    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, d_ff: int,
                 dropout: float, max_seq_len: int, pad_id: int = 0) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.tok = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_seq_len)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = padding_mask(ids, self.pad_id)                  # (B, 1, 1, T)
        x = self.drop(self.pos(self.tok(ids)))                 # (B, T, d)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln_f(x), mask


class EncoderClassifier(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 2, d_ff: int = 512, dropout: float = 0.1, max_seq_len: int = 128,
                 pad_id: int = 0) -> None:
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, d_model, n_heads, n_layers, d_ff, dropout, max_seq_len, pad_id)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))
        self.apply(init_weights)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h, _ = self.encoder(ids)
        return self.head(h[:, 0])                             # <cls> pooling -> (B, C)
