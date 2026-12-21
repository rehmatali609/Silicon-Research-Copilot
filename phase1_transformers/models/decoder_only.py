"""Decoder-only (GPT-style) causal language model.

ids (B, T) -> TokenEmbedding + learned PE -> N x DecoderBlock(no cross-attn,
causal & pad mask) -> LayerNorm -> LM head (weight-tied to embeddings) -> logits (B, T, V)
Training objective: next-token cross-entropy, i.e. predict ids[:, t+1] from ids[:, :t+1].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from phase1_transformers.models.layers import DecoderBlock
from phase1_transformers.models.masks import decoder_self_mask
from phase1_transformers.models.positional import LearnedPositionalEmbedding, TokenEmbedding, init_weights


class DecoderLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 2,
                 d_ff: int = 512, dropout: float = 0.1, max_seq_len: int = 128, pad_id: int = 0) -> None:
        super().__init__()
        self.pad_id, self.max_seq_len = pad_id, max_seq_len
        self.tok = TokenEmbedding(vocab_size, d_model, pad_id)
        self.pos = LearnedPositionalEmbedding(d_model, max_seq_len)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(DecoderBlock(d_model, n_heads, d_ff, dropout, cross_attention=False)
                                    for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok.emb.weight             # weight tying
        self.apply(init_weights)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = decoder_self_mask(ids, self.pad_id)            # (B, 1, T, T)
        x = self.drop(self.pos(self.tok(ids)))
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.ln_f(x))                     # (B, T, V)

    def loss(self, ids: torch.Tensor) -> torch.Tensor:
        logits = self(ids[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1),
                               ignore_index=self.pad_id)

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, max_new_tokens: int = 30, temperature: float = 1.0,
                 top_k: int | None = 20, eos_id: int | None = None) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.max_seq_len:])[:, -1] / max(temperature, 1e-6)
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1) if temperature > 0 else logits.argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return ids
