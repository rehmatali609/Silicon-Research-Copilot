"""Toy datasets for Phase 1, built from the project's own research corpus.

All three tasks re-use paragraph blocks extracted by the Phase 2 ingester
(``data/processed/chunks_p1.jsonl``; reference sections removed):

* encoder-only   : paragraph -> research topic (5 classes, label = topic of source paper)
* decoder-only   : next-token language modelling over paragraphs
* encoder-decoder: paragraph -> heading of the section it belongs to
                   (a one-line "TL;DR"/headline generation task)

Train/validation split is a seeded random split over *paragraphs*, so the same
paragraph never appears in both. Limitation (documented in the report): for
the encoder-decoder task a heading seen in validation may also be the target of
other paragraphs in training.
"""
from __future__ import annotations

import random
import re

import torch
from torch.utils.data import DataLoader, Dataset

from common.utils import load_jsonl
from phase1_transformers.tokenization import BOS, EOS, PAD, WordTokenizer, pad_batch
from phase2_rag.chunking.chunker import is_noise

TOPICS = ["riscv_isa", "riscv_verification", "eda", "placement", "accelerators"]


def clean_heading(h: str) -> str:
    h = re.sub(r"^(\d{1,2}(\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.|[A-H]\.)\s*", "", h).strip(" .:")
    return h.lower()


def load_paragraphs(path: str, seed: int, val_fraction: float) -> tuple[list[dict], list[dict]]:
    rows = [r for r in load_jsonl(path) if not is_noise(r["text"]) and len(r["text"]) >= 80]
    rng = random.Random(seed)
    rng.shuffle(rows)
    n_val = int(len(rows) * val_fraction)
    return rows[n_val:], rows[:n_val]


class ClassificationDataset(Dataset):
    def __init__(self, rows: list[dict], tok: WordTokenizer, max_len: int) -> None:
        self.x = [tok.encode(r["text"], max_len, add_cls=True) for r in rows]
        self.y = [TOPICS.index(r["topic"]) for r in rows]

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return self.x[i], self.y[i]

    @staticmethod
    def collate(batch):
        xs, ys = zip(*batch)
        return torch.tensor(pad_batch(list(xs))), torch.tensor(ys)


class LMDataset(Dataset):
    """Paragraphs are tokenised as <bos> text <eos>, concatenated and cut into windows."""

    def __init__(self, rows: list[dict], tok: WordTokenizer, max_len: int) -> None:
        stream: list[int] = []
        for r in rows:
            stream += tok.encode(r["text"], add_bos=True, add_eos=True)
        w = max_len + 1                       # +1 because inputs/targets are shifted
        self.windows = [stream[i:i + w] for i in range(0, len(stream) - w, max_len)]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        return self.windows[i]

    @staticmethod
    def collate(batch):
        return torch.tensor(pad_batch(list(batch)))


class Seq2SeqDataset(Dataset):
    def __init__(self, rows: list[dict], tok: WordTokenizer, max_src: int, max_tgt: int) -> None:
        keep = [r for r in rows if r["section"] not in ("Front matter",) and len(clean_heading(r["section"])) > 3]
        self.src = [tok.encode(r["text"], max_src) for r in keep]
        self.tgt = [tok.encode(clean_heading(r["section"]), max_tgt, add_bos=True, add_eos=True) for r in keep]
        self.raw = keep

    def __len__(self) -> int:
        return len(self.src)

    def __getitem__(self, i: int):
        return self.src[i], self.tgt[i]

    @staticmethod
    def collate(batch):
        s, t = zip(*batch)
        return torch.tensor(pad_batch(list(s))), torch.tensor(pad_batch(list(t)))


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=ds.collate, generator=g)
