"""The Qwen3 numerics study on one H100. Called by the Modal job.

Phases, each with its own engine in its own process group:

replay   flashinfer_frost without CUDA graphs and with trace replay. agree-0's prompt,
         then e2e1's stock output tokens forced one at a time, so every variant decodes
         the same tokens with real logits:
         - `cute` (Frost off) and `frost` (production), recording every layer's MoE
           inputs and outputs and the logits at every step;
         - Frost only at the split step, and Frost only before it;
         - the per-layer comparison (layers.py) on the two recorded trajectories;
         - sweeps moving Frost through the split step's layers and through the history,
           recording the split step's logits, then the `frost` variant again.
natural  one arm (stock, flashinfer_frost or triton) in production graph mode, as in
         e2e1: the 32 agreement prompts one at a time, 128 greedy tokens each, with the
         top log-probabilities and the two split tokens recorded at every step.

`all` runs replay, then natural for stock, frost and triton, then the reduction.
"""

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from cross_hardware_validation.benchmarks.serving.common import read, write
from cross_hardware_validation.workloads.serving import CHECK, SHORT

from .config import (
    ARMS,
    CAPTURED,
    E2E1,
    EXPERTS_CLASS,
    FROST_TOKEN,
    LAYERS,
    PROMPT_ID,
    PROMPT_TOKENS,
    SPLIT,
    STOCK_TOKEN,
    VARIANTS,
    WATCH,
    engine_options,
    expected_paths,
    sweeps,
)

PROMPTS = {f"agree-{i}": text for i, text in enumerate(CHECK + SHORT)}
NATURAL_TOKENS = 128


def e2e1_trace():
    """agree-0's stock and Frost outputs from e2e1, checked against the recorded split."""
    stock = {r["id"]: r for r in read(f"{E2E1}/stock_agree.json.gz")["requests"]}
    frost = {r["id"]: r for r in read(f"{E2E1}/frost_agree.json.gz")["requests"]}
    s, f = stock[PROMPT_ID], frost[PROMPT_ID]
    if s["input_tokens"] != PROMPT_TOKENS or s["tokens"][:SPLIT] != f["tokens"][:SPLIT]:
        raise RuntimeError("e2e1 agree-0 does not share its first tokens")
    if (s["tokens"][SPLIT], f["tokens"][SPLIT]) != (STOCK_TOKEN, FROST_TOKEN):
        raise RuntimeError(f"e2e1 split tokens {s['tokens'][SPLIT]}, {f['tokens'][SPLIT]}")
    return s["tokens"], f["tokens"]


def position(step, prompt_len=PROMPT_TOKENS):
    """Sequence position of the row whose logits produce output token `step`."""
    return prompt_len - 1 + step


def start(arm, **kwargs):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.pop("VLLM_FLASHINFER_FROST_MAX_TOKENS", None)
    # As in e2e: every engine tunes from scratch, so no tactic compiles mid-run.
    os.environ["VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"] = tempfile.mkdtemp(prefix="fi-autotune-")
    from vllm import LLM

    t0 = time.monotonic()
    llm = LLM(**engine_options(arm, **kwargs))
    setup = llm.collective_rpc("num_setup", kwargs=dict(watch=list(WATCH)))[0]
    expected = {EXPERTS_CLASS[arm]: LAYERS}
    if setup["experts"] != expected:
        raise RuntimeError(f"{arm} runs {setup['experts']}, expected {expected}")
    if arm == "frost" and setup["frost"] != {"2:True": LAYERS}:
        raise RuntimeError(f"Frost cutoff and warmth {setup['frost']}, expected 2 in every layer")
    setup.update(startup_s=time.monotonic() - t0, arm=arm, options=engine_options(arm, **kwargs))
    print("up", arm, round(setup["startup_s"], 1), setup, flush=True)
    return llm, setup


def generate(llm, text, n, trace=None, plan=None, record=None, dump=None):
    """One greedy request on its own; returns tokens, API log-probabilities and what the
    worker recorded."""
    from vllm import SamplingParams

    llm.collective_rpc("num_plan", args=(plan or {},))
    llm.collective_rpc("num_record", kwargs=record or {})
    params = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True, logprobs=1,
                            trace_decode_token_ids=None if trace is None else list(trace[:n]))
    out = llm.generate([text], params, use_tqdm=False)[0]
    counts = llm.collective_rpc("num_dump", args=(str(dump),))[0]
    tokens = list(out.outputs[0].token_ids)
    lps = [d[t].logprob for t, d in zip(tokens, out.outputs[0].logprobs, strict=True)]
    if trace is not None and tokens != list(trace[:n]):
        raise RuntimeError("Trace replay did not force the tokens")
    return dict(tokens=tokens, logprobs=lps, prompt_len=len(out.prompt_token_ids),
                counts=counts, records=torch.load(dump))


def check_paths(res, plan, calls=False):
    """Fails unless every MoE call ran the kernel the plan asked for, at the step the
    worker counted, and (with `calls`) layer 0 recorded every forward once."""
    n = len(res["tokens"])
    if res["records"]["paths"] != expected_paths(plan, n):
        raise RuntimeError(f"Plan {plan} ran {res['records']['paths'][:6]}...")
    if calls:
        steps = [c["step"] for c in res["records"]["calls"] if c["layer"] == 0]
        if steps != list(range(n)):
            raise RuntimeError(f"Layer 0 recorded steps {steps[:6]}..., expected 0..{n - 1}")
    return sum(r["moe_step"] != r["pos"] - res["prompt_len"] + 1 for r in res["records"]["logits"])


def at_split(records, prompt_len):
    row = next(r for r in records["logits"] if r["pos"] == position(SPLIT, prompt_len))
    return dict(argmax=int(row["top_ids"][0]), watch=row["watch"].tolist(),
                top=list(zip(row["top_ids"][:8].tolist(), row["top_lp"][:8].tolist())))


def replay(a):
    out = a.out / "replay"
    out.mkdir(parents=True, exist_ok=True)
    stock, _ = e2e1_trace()
    text = PROMPTS[PROMPT_ID]
    llm, setup = start("frost", graphs=False, trace=True, memory=0.80)
    write(out / "engine.json", setup)
    llm.collective_rpc("num_tactics", args=(str(out / "tactics.json"),))
    split_pos = position(SPLIT)
    files = {}
    for name, plan in VARIANTS.items():
        moe = name in CAPTURED
        n = NATURAL_TOKENS if moe else SPLIT + 1
        files[name] = out / f"{name}.pt"
        t = time.monotonic()
        res = generate(llm, text, n, stock, plan, dict(moe=moe, full_at=[split_pos]),
                       files[name])
        if res["prompt_len"] != PROMPT_TOKENS:
            raise RuntimeError(f"Prompt has {res['prompt_len']} tokens, e2e1 had {PROMPT_TOKENS}")
        lagging = check_paths(res, plan, calls=moe)
        torch.save(dict(res, plan=plan), files[name])
        print("variant", name, res["counts"], at_split(res["records"], PROMPT_TOKENS),
              "sampler rows off the MoE step count:", lagging,
              round(time.monotonic() - t, 1), flush=True)
    t = time.monotonic()
    options = dict(steps=list(range(1, SPLIT + 1)), tactic_steps=[1, SPLIT], expert_steps=[SPLIT])
    summary = llm.collective_rpc("num_compare", args=(
        {k: str(files[k]) for k in CAPTURED}, str(out / "compare.pt"), options))[0]
    print("compare", summary, round(time.monotonic() - t, 1), flush=True)
    write(out / "compare_summary.json", summary)
    results, scratch = {}, out / "sweep.pt"
    for name, plan in [*sweeps(), ("frost_again", VARIANTS["frost"])]:
        if time.monotonic() > a.deadline:
            print("sweeps stopped at the deadline before", name, flush=True)
            break
        res = generate(llm, text, SPLIT + 1, stock, plan, dict(positions=[split_pos]), scratch)
        check_paths(res, plan)
        results[name] = dict(plan=plan, **at_split(res["records"], PROMPT_TOKENS))
        print("sweep", name, results[name]["watch"], flush=True)
    write(out / "sweeps.json", results)
    scratch.unlink(missing_ok=True)


def natural(a):
    out = a.out / "natural"
    out.mkdir(parents=True, exist_ok=True)
    llm, setup = start(a.arm)
    write(out / f"{a.arm}_engine.json", setup)
    llm.collective_rpc("num_tactics", args=(str(out / f"{a.arm}_tactics.json"),))
    scratch, results = out / f"{a.arm}_scratch.pt", {}
    for pid, text in PROMPTS.items():
        # Graph replays skip the MoE wrapper, so only the sampler records here.
        res = generate(llm, text, NATURAL_TOKENS, record=dict(), dump=scratch)
        results[pid] = res
        print("prompt", a.arm, pid, res["prompt_len"], res["counts"], flush=True)
    torch.save(results, out / f"{a.arm}.pt")
    scratch.unlink(missing_ok=True)


def launch(cmd, seconds):
    # The engine core is a grandchild; kill the whole group so it releases the GPU.
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        return proc.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        return None
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def run_all(a):
    """Every phase in order. They are independent, so a failed phase doesn't stop the
    rest; only the overall budget does."""
    from .analysis import reduce

    a.out.mkdir(parents=True, exist_ok=True)
    session = dict(phases=[], status="running", budget_s=a.seconds)
    end = time.monotonic() + a.seconds
    phases = [("replay", [], a.replay_s)] + [(f"natural_{arm}", ["--arm", arm], a.natural_s)
                                              for arm in ARMS]
    try:
        for name, extra, seconds in phases:
            left = end - time.monotonic()
            if left < 240:
                session.update(status="deadline", reason=f"{name}: {left:.0f} s left")
                break
            seconds = int(min(seconds, left - 60))
            cmd = [sys.executable, "-u", "-m", "frost_integration.numerics.run",
                   "--phase", name.split("_")[0], "--out", str(a.out), "--seconds", str(seconds),
                   *extra]
            entry = dict(name=name, start=time.time())
            session["phases"].append(entry)
            write(a.out / "session.json", session)
            print("phase", name, "seconds left", round(left), flush=True)
            t = time.monotonic()
            rc = launch(cmd, seconds + 60)
            entry.update(exit=rc, seconds=time.monotonic() - t)
        else:
            failed = [p["name"] for p in session["phases"] if p["exit"] != 0]
            session.update(status="failed" if failed else "complete", failed=failed)
    finally:
        write(a.out / "session.json", session)
        reduce(a.out)
    return session["status"] == "failed"


def main(a):
    a.deadline = time.monotonic() + a.seconds
    if a.phase == "all":
        return run_all(a)
    {"replay": replay, "natural": natural}[a.phase](a)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("all", "replay", "natural"), required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--replay-s", type=int, default=1500)
    p.add_argument("--natural-s", type=int, default=500)
    sys.exit(main(p.parse_args()))
