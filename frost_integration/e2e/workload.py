"""Request plans. Decode and long cells are Srikar's serving workloads; prefill cells
time the first token of fixed-length prompts cut from the same short paragraphs."""

import json
import random

from cross_hardware_validation.benchmarks.serving.common import plan
from cross_hardware_validation.workloads.serving import CHECK, SHORT

MODELS = {
    # gpu_memory_utilization is Srikar's 0.80 for OLMoE; Qwen3-30B-A3B's 61 GB of BF16
    # weights need more of the card to leave room for the KV cache.
    "olmoe": dict(path="/weights/olmoe", memory=0.80, layers=16, experts=64, cutoff=1,
                  gsm8k=False),
    "qwen3": dict(path="/weights/qwen3", memory=0.90, layers=48, experts=128, cutoff=2,
                  gsm8k=True),
    # Srikar's Phase 3 served this checkpoint on one H100 at this vLLM pin with 0.945 of
    # the card, text only. Its cutoff of 3 acts as 2 under CUDA graphs, which pad a batch
    # of 3 to 4.
    "qwen35": dict(path="/weights/qwen35", memory=0.945, layers=40, experts=256, cutoff=3,
                   gsm8k=False, language_model_only=True, repo="Qwen/Qwen3.5-35B-A3B",
                   revision="2508b2437e382c605eb0fc52b83f5545960f6b4a",
                   cells=[("decode", 1), ("decode", 2), ("decode", 4), ("decode", 8),
                          ("long", 2), ("long", 8), ("prefill2k", 1), ("prefill1k", 8)]),
}
# A CuTe-DSL compile after warmup means an MoE tactic was not compiled at startup, the
# failure a warm autotune cache causes, so the deployment's timings are void. Other
# compiles (Qwen3.5's gated delta-rule Triton kernels meeting a new specialization) are
# outside the MoE path and hit either arm; each trial records them instead.
FATAL_JIT = ("CuTeDSL",)
ARMS = {"stock": "auto", "frost": "flashinfer_frost"}
EXPERTS = {"stock": "FlashInferCuteDSLSm90Experts", "frost": "FlashInferFrostExperts"}
TIMED = [("decode", 1), ("decode", 2), ("decode", 4), ("decode", 8), ("decode", 16),
         ("long", 2), ("long", 8), ("prefill2k", 1), ("prefill1k", 8)]


def cells(model):
    return MODELS[model].get("cells", TIMED)
PREFILL = {"prefill2k": 2000, "prefill1k": 1024}
GSM8K = "/weights/gsm8k_test.jsonl"
GSM8K_PROBLEMS = 250
GSM8K_PROMPT = ("{question}\n"
                "Please reason step by step, and put your final answer within \\boxed{{}}.")


def cell(family, c, rep, tokenizer, smoke=False):
    if family in PREFILL:
        task = prefill(family, c, rep, tokenizer, 2 if smoke else 8)
    else:
        task = plan(family, c, rep, 16 if family == "decode" else 8)
        if smoke:
            task["requests"] = task["requests"][: max(2, c)]
            for row in task["requests"]:
                row["n"] = 32
    return task


def prefill(family, c, rep, tokenizer, n):
    length = PREFILL[family]
    ids = [tokenizer.encode(p, add_special_tokens=False) for p in SHORT]
    rng = random.Random(7300 + rep)
    rows = []
    for i in range(n):
        order = rng.sample(range(len(ids)), len(ids))
        tokens = []
        while len(tokens) < length:
            for j in order:
                tokens += ids[j]
        rows.append(dict(id=f"{family}-{c}-{rep}-{i}", tokens=tokens[:length], n=1, at=0.0))
    return dict(family=family, concurrency=c, repetition=rep, requests=rows)


def agreement(smoke=False, subset=False):
    """Greedy completions one request at a time, where both arms' decode runs Frost."""
    prompts = CHECK + SHORT
    if subset:
        prompts = prompts[:8]
    if smoke:
        prompts = prompts[:4]
    n = 32 if smoke else 128
    rows = [dict(id=f"agree-{i}", text=p, n=n, at=0.0) for i, p in enumerate(prompts)]
    return dict(family="agree", concurrency=1, repetition=0, requests=rows)


def gsm8k(tokenizer, concurrency, smoke=False):
    """The first problems of GSM8K's test split, as non-thinking chat prompts."""
    with open(GSM8K, encoding="utf-8") as f:
        problems = [json.loads(line) for line in f][: 4 if smoke else GSM8K_PROBLEMS]
    rows = []
    for i, p in enumerate(problems):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": GSM8K_PROMPT.format(question=p["question"])}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        gold = p["answer"].rpartition("####")[2].strip()
        rows.append(dict(id=f"gsm8k-{i}", text=text, n=768, at=0.0, gold=gold))
    return dict(family="gsm8k", concurrency=concurrency, repetition=0, requests=rows)
