"""Build the Phase-3 instruction dataset: (question + retrieved context) -> cited answer.

LLM-assisted, extractive and leakage-controlled:

1. Anchor chunks are sampled from the chunk store, EXCLUDING every benchmark
   gold chunk and its neighbours (+/-1 in the same paper).
2. For a "key sentence" of the anchor, the base LLM (Qwen2.5-0.5B-Instruct) writes
   one question (the only LLM-generated text). Questions too similar to any
   benchmark question (cosine >= 0.85) are dropped.
3. Targets are EXTRACTIVE: the answer is the key sentence(s) copied verbatim
   from the anchor, each followed by its chunk id, so no unsupported technical
   fact can enter the training data.
4. Context = anchor + hard negatives from the real retriever, shuffled.

Example types:
  answerable     - 1 anchor, answer cites it
  multi_chunk    - 2 anchors from different papers, answer cites both
  insufficient   - anchor (and its paper) removed from context -> INSUFFICIENT_EVIDENCE
  out_of_domain  - off-topic question + random context -> INSUFFICIENT_EVIDENCE

Usage: python -m phase3_peft.dataset.build_dataset
"""
from __future__ import annotations

import random
import re

import numpy as np

from common.config import load_config
from common.utils import get_logger, load_jsonl, save_json, save_jsonl, set_seed
from phase2_rag.chunking.chunker import SENT_SPLIT
from phase2_rag.embeddings.embedder import Embedder
from phase2_rag.evaluation.benchmark import load_benchmark, resolve_gold
from phase2_rag.generation.prompts import INSUFFICIENT_TOKEN, rag_messages
from phase2_rag.retrieval.retriever import Retriever

log = get_logger("sft_dataset", "sft_dataset.log")

# Off-topic training questions (disjoint from the 4 benchmark OOD questions).
OOD_QUESTIONS = [
    "What is the best way to learn to play the guitar?", "Who painted the Mona Lisa?",
    "How many calories are in a banana?", "What is the plot of the novel Pride and Prejudice?",
    "Which team won the 2014 NBA Finals?", "How do I make a sourdough starter?",
    "What is the population of Tokyo?", "Recommend a good movie for tonight.",
    "How do I change a flat tyre on a bicycle?", "What are the symptoms of the common cold?",
    "Translate 'good morning' into Spanish.", "What is the tallest mountain in Africa?",
    "How should I prepare for a job interview?", "Write a poem about the ocean.",
    "What is the exchange rate between the euro and the dollar?", "Who wrote Romeo and Juliet?",
    "How do vaccines train the immune system?", "What is a good diet for losing weight?",
    "Explain the rules of cricket.", "What year did the Roman Empire fall?",
    "How do I grow tomatoes on a balcony?", "What are the main causes of inflation?",
    "Which planet has the most moons?", "How do I reset my email password?",
    "What is the capital of Australia?", "Suggest a name for my new puppy.",
    "How long should I boil an egg?", "Who is the current president of Brazil?",
    "What is the meaning of the word 'serendipity'?", "How do I knit a scarf?",
    "What are good tourist attractions in Istanbul?", "How does a stock market index work?",
    "Explain how to play chess openings.", "What is the boiling point of water at high altitude?",
    "Who discovered penicillin?", "How do I write a cover letter?",
    "What causes rainbows?", "Recommend a workout routine for beginners.",
    "How do I bake a birthday cake?", "Which language is spoken in Brazil?",
]

QUESTION_PROMPT = ("Write ONE short, specific question that is answered by the following sentence from a "
                   "research paper. Mention the specific technique or system by name. Output only the question.\n\n"
                   "Sentence: {sent}\n\nQuestion:")


def good_sentences(text: str) -> list[str]:
    out = []
    for s in SENT_SPLIT.split(text):
        s = s.strip()
        letters = sum(c.isalpha() for c in s)
        if 70 <= len(s) <= 320 and letters / len(s) > 0.75 and not re.match(r"^(Fig|Table|TABLE|FIGURE|\[|\(|\d)", s) \
                and not re.search(r"\[\d|et al\.$|https?://|@", s) and s.endswith("."):
            out.append(s)
    return out


def make_example(kind: str, question: str, ctx: list[dict], answer: str, max_chars: int, meta: dict) -> dict:
    return {"kind": kind, "question": question, "context_ids": [c["chunk_id"] for c in ctx],
            "messages": rag_messages(question, ctx, max_chars) + [{"role": "assistant", "content": answer}],
            **meta}


def main() -> None:
    from phase2_rag.generation.llm import LocalLLM

    pcfg, rcfg = load_config("peft"), load_config("rag")
    dcfg = pcfg["dataset"]
    set_seed(pcfg["seed"])
    rng = random.Random(pcfg["seed"])
    emb = Embedder.from_config(rcfg)
    ret = Retriever.from_config(rcfg, embedder=emb)
    chunks = ret.store.meta
    by_id = {c["chunk_id"]: c for c in chunks}
    bench = load_benchmark()
    gold = resolve_gold(bench, chunks)

    # ---- leakage control ---------------------------------------------------
    banned = set()
    for ids in gold.values():
        for cid in ids:
            pid, n = cid.split("_C")
            for d in (-1, 0, 1):
                banned.add(f"{pid}_C{int(n) + d:03d}")
    bench_vecs = emb.embed_queries([q["question"] for q in bench])
    pool = [c for c in chunks if c["chunk_id"] not in banned and c["section"] != "Front matter" and good_sentences(c["text"])]
    rng.shuffle(pool)
    log.info("anchor pool: %d chunks (banned %d benchmark-related chunks)", len(pool), len(banned))

    llm = LocalLLM(pcfg["base_model"], max_new_tokens=40)
    max_chars = dcfg["max_context_chars"]
    k_ctx = dcfg["contexts_per_example"]

    def ask_question(sent: str) -> str | None:
        q, _ = llm.chat([{"role": "user", "content": QUESTION_PROMPT.format(sent=sent)}], max_new_tokens=40)
        q = q.strip().split("\n")[0].strip().strip('"')
        if not q.endswith("?") or not (15 <= len(q) <= 200):
            return None
        qv = emb.embed_queries([q])[0]
        if float(np.max(bench_vecs @ qv)) >= 0.85:      # too close to a benchmark question
            return None
        return q

    def answer_for(anchor: dict) -> tuple[str, list[str]]:
        sents = good_sentences(anchor["text"])
        i = rng.randrange(len(sents))
        chosen = sents[i:i + 2] if i + 1 < len(sents) and rng.random() < 0.5 else [sents[i]]
        return " ".join(f"{s[:-1]} [{anchor['chunk_id']}]." for s in chosen), chosen

    def negatives(question: str, exclude_papers: set[str], exclude_ids: set[str], n: int) -> list[dict]:
        r = ret.retrieve(question, k=25)
        return [c for c in r.chunks if c["paper_id"] not in exclude_papers and c["chunk_id"] not in exclude_ids][:n]

    def strip_scores(c: dict) -> dict:
        return {k: v for k, v in c.items() if k not in ("rank", "score", "dense_score")}

    examples: list[dict] = []
    it = iter(pool)
    # ---- answerable --------------------------------------------------------
    while sum(e["kind"] == "answerable" for e in examples) < dcfg["n_answerable"]:
        a = next(it)
        ans, chosen = answer_for(a)
        q = ask_question(chosen[0])
        if not q:
            continue
        ctx = [a] + negatives(q, set(), {a["chunk_id"]}, k_ctx - 1)
        rng.shuffle(ctx)
        examples.append(make_example("answerable", q, [strip_scores(c) for c in ctx], ans, max_chars,
                                     {"anchor_ids": [a["chunk_id"]], "source_sentences": chosen}))
        if len(examples) % 50 == 0:
            log.info("%d examples", len(examples))
    # ---- multi-chunk -------------------------------------------------------
    while sum(e["kind"] == "multi_chunk" for e in examples) < dcfg["n_multi_chunk"]:
        a, b = next(it), next(it)
        if a["paper_id"] == b["paper_id"]:
            continue
        ans_a, ch_a = answer_for(a)
        ans_b, ch_b = answer_for(b)
        qa, qb = ask_question(ch_a[0]), ask_question(ch_b[0])
        if not qa or not qb:
            continue
        q = f"{qa} Also, {qb[0].lower() + qb[1:]}"
        ctx = [a, b] + negatives(qa, set(), {a["chunk_id"], b["chunk_id"]}, max(0, k_ctx - 2))
        rng.shuffle(ctx)
        examples.append(make_example("multi_chunk", q, [strip_scores(c) for c in ctx], f"{ans_a} {ans_b}", max_chars,
                                     {"anchor_ids": [a["chunk_id"], b["chunk_id"]], "source_sentences": ch_a + ch_b}))
    # ---- insufficient evidence ----------------------------------------------
    while sum(e["kind"] == "insufficient" for e in examples) < dcfg["n_insufficient"]:
        a = next(it)
        _, chosen = answer_for(a)
        q = ask_question(chosen[0])
        if not q:
            continue
        ctx = negatives(q, {a["paper_id"]}, set(), k_ctx)
        if len(ctx) < k_ctx:
            continue
        examples.append(make_example("insufficient", q, [strip_scores(c) for c in ctx], INSUFFICIENT_TOKEN, max_chars,
                                     {"anchor_ids": [a["chunk_id"]], "source_sentences": chosen}))
    # ---- out of domain -----------------------------------------------------
    for q in OOD_QUESTIONS[: dcfg["n_out_of_domain"]]:
        ctx = rng.sample(chunks, k_ctx)
        examples.append(make_example("out_of_domain", q, [strip_scores(c) for c in ctx], INSUFFICIENT_TOKEN, max_chars,
                                     {"anchor_ids": [], "source_sentences": []}))

    # ---- automated verification + split -----------------------------------
    for e in examples:
        ctx_text = " ".join(by_id[c]["text"] for c in e["context_ids"])
        if e["kind"] in ("answerable", "multi_chunk"):
            # every target sentence is copied verbatim from a context passage that it cites
            e["auto_check"] = all(s in ctx_text for s in e["source_sentences"]) and \
                all(a in e["context_ids"] for a in e["anchor_ids"])
        elif e["kind"] == "insufficient":
            # the answering passage and every passage of its paper are absent from the context
            pids = {by_id[a]["paper_id"] for a in e["anchor_ids"]}
            e["auto_check"] = all(by_id[c]["paper_id"] not in pids for c in e["context_ids"])
        else:
            e["auto_check"] = e["messages"][-1]["content"] == INSUFFICIENT_TOKEN
    save_jsonl(examples, "data/processed/sft_all_unchecked.jsonl")   # cache before checking
    bad = [e for e in examples if not e["auto_check"]]
    if bad:
        raise RuntimeError(f"{len(bad)} examples failed the extractive-faithfulness check")
    rng.shuffle(examples)
    n_val = int(len(examples) * dcfg["val_fraction"])
    val, train = examples[:n_val], examples[n_val:]
    save_jsonl(train, dcfg["train_path"])
    save_jsonl(val, dcfg["val_path"])
    stats = {"total": len(examples), "train": len(train), "val": len(val),
             "by_kind": {k: sum(e["kind"] == k for e in examples) for k in
                         ("answerable", "multi_chunk", "insufficient", "out_of_domain")},
             "banned_benchmark_chunks": len(banned), "question_generator": pcfg["base_model"],
             "leakage_checks": ["benchmark gold chunks and +/-1 neighbours never used as anchors",
                                "generated questions with cosine >= 0.85 to any benchmark question discarded",
                                "OOD training questions disjoint from benchmark OOD questions"]}
    save_json(stats, "results/metrics/sft_dataset_stats.json")
    # CSV for the team's manual verification of the validation split
    import csv
    from common.config import resolve
    with open(resolve("data/evaluation/sft_val_manual_check.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "kind", "question", "target_answer", "question_is_answerable_by_target(Y/N)",
                    "target_is_faithful(Y/N)", "checked_by", "notes"])
        for i, e in enumerate(val):
            w.writerow([i, e["kind"], e["question"], e["messages"][-1]["content"], "", "", "", ""])
    log.info("dataset: %s", stats)


if __name__ == "__main__":
    main()
