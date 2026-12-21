"""Phase 3 tests. Fast tests check dataset files/format; `slow` tests load the base model."""
import json

import pytest

from common.config import load_config, resolve
from common.utils import load_jsonl
from phase2_rag.generation.prompts import INSUFFICIENT_TOKEN

PCFG = load_config("peft")
TRAIN, VAL = resolve(PCFG["dataset"]["train_path"]), resolve(PCFG["dataset"]["val_path"])
needs_data = pytest.mark.skipif(not TRAIN.exists(), reason="run `python main.py build-sft` first")
ADAPTER = resolve(PCFG["training"]["output_dir"])
needs_adapter = pytest.mark.skipif(not (ADAPTER / "adapter_config.json").exists(), reason="run `python main.py train-lora`")


@needs_data
def test_dataset_size_and_format():
    tr, va = load_jsonl(TRAIN), load_jsonl(VAL)
    assert 300 <= len(tr) + len(va) <= 800                # handout: 300-800 examples
    for e in tr + va:
        roles = [m["role"] for m in e["messages"]]
        assert roles == ["system", "user", "assistant"]
        ans = e["messages"][-1]["content"]
        if e["kind"] in ("insufficient", "out_of_domain"):
            assert ans == INSUFFICIENT_TOKEN
        else:
            for a in e["anchor_ids"]:
                assert f"[{a}]" in ans and a in e["context_ids"]   # citations point into the context
        assert e["auto_check"]


@needs_data
@pytest.mark.skipif(not resolve("data/processed/chunks.jsonl").exists(), reason="run `python main.py ingest` first")
def test_no_benchmark_leakage():
    from phase2_rag.evaluation.benchmark import load_benchmark, resolve_gold

    chunks = load_jsonl("data/processed/chunks.jsonl")
    gold = {c for ids in resolve_gold(load_benchmark(), chunks).values() for c in ids}
    bench_q = {q["question"].lower() for q in load_benchmark()}
    for e in load_jsonl(TRAIN) + load_jsonl(VAL):
        assert not (set(e["anchor_ids"]) & gold)
        assert e["question"].lower() not in bench_q
    assert not ({e["question"] for e in load_jsonl(TRAIN)} & {e["question"] for e in load_jsonl(VAL)})


@pytest.mark.slow
@needs_data
def test_tokenization_masks_prompt_tokens():
    from transformers import AutoTokenizer

    from phase3_peft.training.train_lora import tokenize_example

    tok = AutoTokenizer.from_pretrained(PCFG["base_model"])
    ex = tokenize_example(tok, load_jsonl(TRAIN)[0]["messages"], 2048)
    assert ex is not None and len(ex["input_ids"]) == len(ex["labels"])
    n_ans = sum(l != -100 for l in ex["labels"])
    assert 0 < n_ans < len(ex["labels"]) / 2               # only the answer is supervised


@pytest.mark.slow
def test_lora_config_and_trainable_parameters():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    l = PCFG["lora"]
    m = AutoModelForCausalLM.from_pretrained(PCFG["base_model"], dtype=torch.float32)
    total = sum(p.numel() for p in m.parameters())
    pm = get_peft_model(m, LoraConfig(r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
                                      target_modules=l["target_modules"], task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    assert 0 < trainable / total < 0.01                     # < 1 % of the weights are trained
    names = [n for n, p in pm.named_parameters() if p.requires_grad]
    assert all("lora_" in n for n in names)


@pytest.mark.slow
@needs_adapter
def test_adapter_reload_and_inference():
    from phase2_rag.generation.llm import LocalLLM

    llm = LocalLLM(PCFG["base_model"], adapter_path=PCFG["training"]["output_dir"], max_new_tokens=20)
    out, info = llm.chat([{"role": "user", "content": "Say OK."}])
    assert isinstance(out, str) and info["new_tokens"] > 0
    summ = json.loads((ADAPTER / "training_summary.json").read_text())
    assert summ["lora_r"] == PCFG["lora"]["r"] and summ["optimizer_steps"] > 0
