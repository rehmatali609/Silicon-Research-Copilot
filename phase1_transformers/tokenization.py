"""A from-scratch word-level tokenizer (no external tokenizer libraries).

Text is lower-cased and split into words / numbers / punctuation with a regex.
The vocabulary keeps the ``vocab_size`` most frequent training tokens with
frequency >= ``min_freq``; everything else maps to <unk>.

Special tokens:
    <pad>=0  padding (masked out of attention and loss)
    <unk>=1  out-of-vocabulary
    <bos>=2  beginning of sequence (decoder start symbol)
    <eos>=3  end of sequence
    <cls>=4  classification token for the encoder-only model
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>", "<cls>"]
PAD, UNK, BOS, EOS, CLS = range(5)
WORD = re.compile(r"[a-z]+(?:[-'][a-z]+)*|\d+(?:\.\d+)?|[^\sa-z\d]")


class WordTokenizer:
    def __init__(self, itos: list[str]) -> None:
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}

    @staticmethod
    def split(text: str) -> list[str]:
        return WORD.findall(text.lower())

    @classmethod
    def train(cls, texts: list[str], vocab_size: int, min_freq: int = 2) -> "WordTokenizer":
        cnt = Counter(t for s in texts for t in cls.split(s))
        words = [w for w, c in cnt.most_common(vocab_size - len(SPECIALS)) if c >= min_freq]
        return cls(SPECIALS + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int | None = None, add_bos: bool = False,
               add_eos: bool = False, add_cls: bool = False) -> list[int]:
        ids = [self.stoi.get(t, UNK) for t in self.split(text)]
        prefix = ([CLS] if add_cls else []) + ([BOS] if add_bos else [])
        suffix = [EOS] if add_eos else []
        if max_len is not None:
            ids = ids[: max_len - len(prefix) - len(suffix)]
        return prefix + ids + suffix

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        toks = [self.itos[i] for i in ids if not (skip_special and i in (PAD, BOS, EOS, CLS))]
        text = " ".join(toks)
        return re.sub(r" ([.,;:)\]?!])", r"\1", re.sub(r"([(\[]) ", r"\1", text))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


def pad_batch(seqs: list[list[int]], pad_id: int = PAD) -> list[list[int]]:
    """Right-pad a list of id lists to the same length."""
    n = max(len(s) for s in seqs)
    return [s + [pad_id] * (n - len(s)) for s in seqs]
