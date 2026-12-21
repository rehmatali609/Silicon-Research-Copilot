"""Encoder-decoder (T5/BART-style) sequence-to-sequence Transformer.

src (B, S) -> TransformerEncoder -> memory (B, S, d)
tgt_in (B, T) = <bos> y_1 .. y_{T-1}
decoder: N x DecoderBlock(masked self-attn with causal&pad mask,
                          cross-attn over memory with source pad mask, FFN)
-> LayerNorm -> LM head -> logits (B, T, V); loss = CE(logits, tgt_out = y_1 .. y_T <eos>)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from phase1_transformers.models.encoder_only import TransformerEncoder
from phase1_transformers.models.layers import DecoderBlock
from phase1_transformers.models.masks import decoder_self_mask
from phase1_transformers.models.positional import SinusoidalPositionalEncoding, TokenEmbedding, init_weights


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 2,
                 d_ff: int = 512, dropout: float = 0.1, max_seq_len: int = 128, max_tgt_len: int = 32,
                 pad_id: int = 0) -> None:
        super().__init__()
        self.pad_id, self.max_tgt_len = pad_id, max_tgt_len
        self.encoder = TransformerEncoder(vocab_size, d_model, n_heads, n_layers, d_ff, dropout, max_seq_len, pad_id)
        self.tok = self.encoder.tok                           # shared source/target vocabulary
        self.pos = SinusoidalPositionalEncoding(d_model, max(max_seq_len, max_tgt_len))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(DecoderBlock(d_model, n_heads, d_ff, dropout, cross_attention=True)
                                    for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok.emb.weight
        self.apply(init_weights)

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        self_mask = decoder_self_mask(tgt_in, self.pad_id)
        x = self.drop(self.pos(self.tok(tgt_in)))
        for blk in self.blocks:
            x = blk(x, self_mask, memory, src_mask)
        return self.lm_head(self.ln_f(x))

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, src_mask = self.encoder(src)
        return self.decode(tgt_in, memory, src_mask)

    def loss(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """tgt = <bos> y_1 ... y_T <eos> (padded). Teacher forcing."""
        logits = self(src, tgt[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1),
                               ignore_index=self.pad_id)

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, bos_id: int, eos_id: int, max_len: int | None = None) -> torch.Tensor:
        self.eval()
        memory, src_mask = self.encoder(src)
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len or self.max_tgt_len):
            nxt = self.decode(ys, memory, src_mask)[:, -1].argmax(-1, keepdim=True)
            nxt[done] = self.pad_id
            ys = torch.cat([ys, nxt], 1)
            done |= nxt.squeeze(1) == eos_id
            if done.all():
                break
        return ys
