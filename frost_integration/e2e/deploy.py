"""One model deployment for one arm and one or more repetitions. Called by run.py.

Engine settings follow Srikar's serving worker (cross_hardware_validation/benchmarks/
serving/worker.py): BF16, TP1, seed 73, 2,048-token context and scheduling budget, 16
sequence slots, prefix caching off, production graph mode. Only the MoE backend differs
between arms. Each arm's first deployment also runs the accuracy checks and a short
profile after its timed trials; later ones repeat a greedy subset for determinism.

Every deployment records the tactics FlashInfer's autotuner chose, and GPU clocks and
any kernel compilations during each trial. It fails if an MoE kernel compiled during its
trials. With --pinned it serves a pinned autotune store instead of tuning (tactics.py).
"""

import argparse
import asyncio
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from cross_hardware_validation.benchmarks.serving.common import digest, plan, write

from . import tactics
from .client import batch
from .telemetry import Monitor, summary
from .workload import ARMS, EXPERTS, FATAL_JIT, MODELS, agreement, cell, cells, gsm8k


def memory():
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
             "-i", "0"], timeout=5, text=True)
        used, total = map(int, text.strip().split(","))
        return dict(used_mib=used, total_mib=total)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def engine_options(model, arm):
    return dict(
        model=MODELS[model]["path"],
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        max_model_len=2048,
        gpu_memory_utilization=MODELS[model]["memory"],
        enable_prefix_caching=False,
        enforce_eager=False,
        seed=73,
        disable_log_stats=True,
        worker_extension_cls="frost_integration.e2e.extension.FrostProbe",
        moe_backend=ARMS[arm],
        # Multimodal checkpoints (Qwen3.5) serve text only, as in Srikar's Phase 3.
        **({"language_model_only": True} if MODELS[model].get("language_model_only") else {}),
    )


def start_engine(a):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.pop("VLLM_FLASHINFER_FROST_MAX_TOKENS", None)
    # On a cache hit FlashInfer skips tuning, which is also what compiles the CuTe-DSL
    # tactics, so a later deployment would compile them mid-trial. Every deployment
    # tunes from scratch like a first start, unless it serves a pinned store, whose
    # tactics the worker extension compiles for every bucket before graph capture.
    root = tempfile.mkdtemp(prefix="fi-autotune-")
    os.environ["VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"] = root
    if a.pinned:
        shutil.copytree(a.pinned / "v2", Path(root) / "v2")
        os.environ["FROST_E2E_PRECOMPILE"] = "1"
    else:
        os.environ.pop("FROST_E2E_PRECOMPILE", None)
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM

    options = engine_options(a.model, a.arm)
    llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**options),
                                    usage_context=UsageContext.OPENAI_API_SERVER)
    return llm, options


def engine_record(llm, options):
    from importlib.metadata import version

    cfg = llm.vllm_config
    graph = cfg.compilation_config
    if str(graph.cudagraph_mode).split(".")[-1] == "NONE":
        raise ValueError("Production graph capture disabled")
    cache = cfg.cache_config
    return dict(
        args=options,
        vllm=version("vllm"),
        flashinfer=version("flashinfer-python"),
        architecture=cfg.model_config.hf_config.architectures,
        dtype=str(cfg.model_config.dtype),
        graph_mode=str(graph.cudagraph_mode),
        capture_sizes=graph.cudagraph_capture_sizes,
        compile_mode=str(graph.mode),
        num_gpu_blocks=cache.num_gpu_blocks,
        block_size=cache.block_size,
        kv_cache_tokens=(cache.num_gpu_blocks or 0) * cache.block_size,
        kernel=str(cfg.kernel_config),
        autotune_cache=os.environ.get("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"),
        memory=memory(),
    )


def check_status(status, arm, model):
    """Fails fast if the arm runs the wrong experts or Frost is missing from graphs."""
    layers, cutoff = model["layers"], model["cutoff"]
    if status["experts"] != {EXPERTS[arm]: layers}:
        raise RuntimeError(f"{arm} runs {status['experts']}, expected {layers} {EXPERTS[arm]}")
    frost = {r["tokens"]: r["calls"] for r in status["captured"] if r["path"] == "frost"}
    if arm == "stock":
        if frost:
            raise RuntimeError(f"stock captured Frost calls {frost}")
        return
    if status["frost_max_tokens"] != {str(cutoff): layers}:
        raise RuntimeError(f"Frost cutoffs {status['frost_max_tokens']}, expected {cutoff}")
    if set(status["frost_warm"]) != {"True"}:
        raise RuntimeError(f"Frost not warm in every layer: {status['frost_warm']}")
    uneven = any(n % layers for n in frost.values())
    if any(t > cutoff for t in frost) or not frost.get(1) or uneven:
        raise RuntimeError(f"Captured Frost calls {frost} do not match cutoff {cutoff}")


def require_ok(trial):
    if trial["metrics"]["failures"]:
        errors = [r["error"] for r in trial["requests"] if r["error"]]
        raise ValueError(f"Request failed: {errors[0]}")


def check_jit(status):
    fatal = [j for j in status.get("jit", []) if j["backend"] in FATAL_JIT]
    if fatal:
        raise RuntimeError(f"MoE kernels compiled during inference: {fatal}")


def new_jit(before, after):
    return {k: n - before.get(k, 0) for k, n in after.items() if n > before.get(k, 0)}


async def timed(llm, a, tokenizer, gpu):
    for rep in a.reps:
        for family, c in cells(a.model):
            dst = a.out / "raw" / f"{a.arm}_{family}_c{c}_{rep}.json.gz"
            if dst.exists():
                continue
            key = f"{family}_c{c}_{rep}"
            task = cell(family, c, rep, tokenizer, a.smoke)
            require_ok(await batch(llm, plan("warm", c, rep, c), "warm_" + key))
            jit = (await llm.collective_rpc("frost_jit"))[0]
            t0 = time.time()
            result = await batch(llm, task, key)
            t1 = time.time()
            result.update(variant=a.arm, deployment=a.name, memory=memory(), epoch=time.time(),
                          prompts=[digest(r.get("text") or r["tokens"]) for r in task["requests"]],
                          gpu=summary(gpu.samples, t0, t1),
                          jit=new_jit(jit, (await llm.collective_rpc("frost_jit"))[0]))
            write(dst, result)
            m = result["metrics"]
            print("trial", dst.name, round(m["tok_s"], 2), round(result["seconds"], 3), flush=True)
            require_ok(result)


async def accuracy(llm, a, tokenizer, model):
    dest = a.out / "accuracy"
    if a.first:
        trial = await batch(llm, agreement(a.smoke), "agree", check=True)
        trial.update(variant=a.arm, deployment=a.name)
        write(dest / f"{a.arm}_agree.json.gz", trial)
        require_ok(trial)
        print("agreement", a.arm, round(trial["seconds"], 2), flush=True)
        if model["gsm8k"]:
            task = gsm8k(tokenizer, model["cutoff"], a.smoke)
            trial = await batch(llm, task, "gsm8k", fixed=False)
            for row, spec in zip(trial["requests"], task["requests"], strict=True):
                row.update(text=tokenizer.decode(row["tokens"], skip_special_tokens=True),
                           gold=spec["gold"])
            trial.update(variant=a.arm, deployment=a.name)
            write(dest / f"{a.arm}_gsm8k.json.gz", trial)
            require_ok(trial)
            print("gsm8k", a.arm, round(trial["seconds"], 2), flush=True)
    else:
        trial = await batch(llm, agreement(a.smoke, subset=True), "recheck", check=True)
        trial.update(variant=a.arm, deployment=a.name)
        write(dest / f"{a.arm}_recheck_{a.name}.json.gz", trial)
        require_ok(trial)


async def profile(llm, a, model):
    """Kernel counts during graph-replayed decode at and above the cutoff."""
    windows = {}
    for c in sorted({1, model["cutoff"], 4}):
        task = plan("decode", c, 0, c)
        for row in task["requests"]:
            row["n"] = 32
        await llm.collective_rpc("frost_profile", args=(True,))
        trial = await batch(llm, task, f"profile_c{c}")
        kernels = await llm.collective_rpc("frost_profile", args=(False,))
        windows[str(c)] = dict(kernels=kernels[0], seconds=trial["seconds"])
    write(a.out / "trace" / f"{a.arm}.json", windows)


async def run(a):
    t0 = time.monotonic()
    model = MODELS[a.model]
    llm, options = start_engine(a)
    record = a.out / "deployments" / f"{a.name}.json"
    try:
        rec = engine_record(llm, options)
        rec.update(startup_s=time.monotonic() - t0, arm=a.arm, model=a.model, reps=a.reps,
                   first=a.first)
        status = (await llm.collective_rpc("frost_status"))[0]
        rec["startup_status"] = status
        if not rec["kv_cache_tokens"] and status["kv"]["num_gpu_blocks"]:
            kv = status["kv"]
            rec.update(num_gpu_blocks=kv["num_gpu_blocks"],
                       kv_cache_tokens=kv["num_gpu_blocks"] * kv["block_size"])
        store = a.out / "autotune" / a.name
        tactics.snapshot(rec["autotune_cache"], store)
        rec.update(pinned=str(a.pinned) if a.pinned else None,
                   tactics=tactics.table(tactics.entries(store)))
        if a.pinned:
            rec["pinned_problems"] = tactics.verify(a.pinned, store)
        write(record, rec)
        print("up", a.name, round(rec["startup_s"], 1), rec["graph_mode"], rec["capture_sizes"],
              status["experts"], status["frost_max_tokens"], flush=True)
        print("tactics", a.name, [(r["kind"], r["tokens"], r["tactic"]) for r in rec["tactics"]
                                  if r["kind"] == "frost"], len(rec["tactics"]), "entries",
              "precompiled", status.get("precompile"), flush=True)
        check_status(status, a.arm, model)
        if rec.get("pinned_problems"):
            raise RuntimeError(f"Pinned store not served as pinned: {rec['pinned_problems']}")
        check_jit(status)
        await llm.collective_rpc("frost_reset")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model["path"])
        require_ok(await batch(llm, plan("warm", 8, 0, 8), "warm"))
        t = time.monotonic()
        with Monitor() as gpu:
            await timed(llm, a, tokenizer, gpu)
        rec["timed_s"] = time.monotonic() - t
        rec["telemetry_error"] = gpu.error
        write(a.out / "telemetry" / f"{a.name}.json.gz", gpu.samples)
        rec["status"] = (await llm.collective_rpc("frost_status"))[0]
        write(record, rec)
        check_jit(rec["status"])
        t = time.monotonic()
        await accuracy(llm, a, tokenizer, model)
        rec["accuracy_s"] = time.monotonic() - t
        rec["status"] = (await llm.collective_rpc("frost_status"))[0]
        rec["memory_end"] = memory()
        if a.first:
            await profile(llm, a, model)
        rec["lifetime_s"] = time.monotonic() - t0
        rec["complete"] = True
        write(record, rec)
    finally:
        llm.shutdown(timeout=10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, nargs="*", default=[])
    p.add_argument("--first", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pinned", type=Path, help="pinned autotune store (tactics.py) to serve")
    asyncio.run(run(p.parse_args()))
