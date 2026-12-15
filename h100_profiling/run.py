"""Expert-block sweep: ceiling, router, Triton tile selection, checks and paired timing.

python -m h100_profiling.run --image vllm --shapes olmoe --out /out/vllm-olmoe
"""

import argparse
import gzip
import importlib.metadata as md
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

from . import arms as A
from .shapes import SHAPES, TOKENS, routing, weights
from .timing import ceiling, cold, graph, paired

CEILING_MB = (25, 50, 75, 100, 200, 400, 800)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".gz":
        with gzip.open(tmp, "wt") as f:
            json.dump(obj, f)
    else:
        tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(path)


def manifest():
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.max.sm,clocks.max.mem,power.limit",
         "--format=csv"], capture_output=True, text=True,
    ).stdout
    pk = {}
    for n in ("torch", "vllm", "triton", "flashinfer-python", "nvidia-cutlass-dsl"):
        try:
            pk[n] = md.version(n)
        except md.PackageNotFoundError:
            pk[n] = None
    p = torch.cuda.get_device_properties(0)
    return dict(device=p.name, sms=p.multi_processor_count, capability=torch.cuda.get_device_capability(),
                l2_bytes=getattr(p, "L2_cache_size", None), cuda=torch.version.cuda, smi=smi, packages=pk)


def batches(shape, wanted):
    """DeepSeek-V3's 22.5 GB layer cannot hold every weight layout at once."""
    if shape.layer_bytes < 10e9:
        return [list(wanted)]
    first = [a for a in wanted if a.startswith(("triton", "cutedsl"))]
    rest = [a for a in wanted if a not in first]
    return [first, ["triton_shipped", *rest]] if rest else [first]


def build(shape, names, w13, w2, inp):
    out, notes = {}, {}
    triton = None
    for name in names:
        try:
            if name.startswith("triton"):
                if triton is None:
                    triton = A.vllm_layer(shape, "TRITON", w13, w2)
                out[name] = A.VllmArm(*triton, inp)
            elif name == "cutedsl":
                out[name] = A.VllmArm(*A.vllm_layer(shape, "FLASHINFER_CUTEDSL", w13, w2), inp, autotune=True)
            elif name == "cutedsl_fused_finalize":
                base = out.get("cutedsl") or A.VllmArm(
                    *A.vllm_layer(shape, "FLASHINFER_CUTEDSL", w13, w2), inp, autotune=True)
                out[name] = A.VllmArm(base.runner, base.ex, inp, capture=A.fused_finalize, autotune=True)
            elif name == "cutlass":
                out[name] = A.VllmArm(*A.vllm_layer(shape, "FLASHINFER_CUTLASS", w13, w2), inp, autotune=True)
            elif name == "fp8_triton":
                out[name] = A.Fp8Arm(shape, w13, w2, inp)
            elif name == "colonels":
                out[name] = A.ColonelsArm(shape, w13, w2, inp)
            else:
                raise ValueError(name)
        except Exception as exc:  # record unsupported backends and continue
            notes[name] = f"build failed: {type(exc).__name__}: {exc}"[:2000]
            print("SKIP", shape.name, name, notes[name], flush=True)
    return out, notes


def select_triton(shape, tokens, arm, reps):
    """Choose FC1 (shared) and then FC2 tiles on the development input only."""
    rows = []

    def score(fc1, fc2=None):
        try:
            with A.triton_variant(shape, fc1=fc1, fc2=fc2):
                g, _ = graph(arm)
            us = cold(g, reps)
            del g
        except Exception as exc:
            us = None
            rows.append(dict(fc1=fc1, fc2=fc2, error=f"{type(exc).__name__}: {exc}"[:300]))
            return float("inf")
        rows.append(dict(fc1=fc1, fc2=fc2, us=us))
        return us

    shipped = A.shipped_config(shape, tokens)
    pool = A.candidates(16)
    if shipped not in pool:
        pool.append(shipped)
    fc1 = min(pool, key=lambda c: score(c))
    same_m = [c for c in A.candidates(fc1["BLOCK_SIZE_M"])]
    fc2 = min(same_m, key=lambda c: score(fc1, c))
    return shipped, fc1, fc2, rows


def capture(shape, name, arm, tune):
    if name == "triton_shipped":
        ctx = A.triton_variant(shape)
    elif name == "triton_tuned":
        ctx = A.triton_variant(shape, fc1=tune["fc1"])
    elif name == "triton_fc2":
        ctx = A.triton_variant(shape, fc1=tune["fc1"], fc2=tune["fc2"])
    elif name == "triton_swapab":
        ctx = A.triton_variant(shape, swapab=True)
    else:
        ctx = arm.capture()
    with ctx:
        return graph(arm)


def check(out, ref, name):
    out = out.float().reshape(ref.shape)
    rel = (out - ref).norm().item() / max(ref.norm().item(), 1e-12)
    limit = 0.08 if name == "fp8_triton" else 0.02
    return dict(rel_l2=rel, limit=limit, passed=bool(rel < limit and torch.isfinite(out).all()))


def router_us(shape, tokens, reps):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

    gate = torch.randn(shape.experts, shape.hidden, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(tokens, shape.hidden, device="cuda", dtype=torch.bfloat16)

    def fn():
        logits = torch.nn.functional.linear(x, gate)
        return fused_topk(x, logits, shape.top_k, shape.renormalize)

    g, _ = graph(fn)
    return cold(g, reps)


def run_shape(shape, wanted, a, out):
    w13, w2 = weights(shape)
    result = dict(shape=shape.__dict__, arms=list(wanted), tokens={}, notes={})
    for b, names in enumerate(batches(shape, wanted)):
        inputs = {t: A.Inputs(shape, t) for t in a.tokens}
        built, notes = build(shape, names, w13, w2, inputs[a.tokens[0]])
        result["notes"].update(notes)
        result.setdefault("kernels", {}).update({n: arm.kernel for n, arm in built.items()})
        for t in a.tokens:
            inp = inputs[t]
            row = result["tokens"].setdefault(str(t), dict(checks={}, samples={}, warm_errors={}))
            for arm in built.values():
                arm.inp = inp
            dev = routing(shape, t, seed=1000 + t)
            groups = [routing(shape, t, seed=2000 + 100 * g + t) for g in range(a.groups)]
            with A.context(t):
                if "router_us" not in row:
                    row["router_us"] = router_us(shape, t, a.reps)
                inp.load(*dev)
                live = {}
                for name, arm in built.items():
                    try:
                        if name.startswith("triton"):
                            with A.triton_variant(shape):
                                arm.warm()
                        else:
                            arm.warm()
                        live[name] = arm
                    except Exception as exc:
                        row["warm_errors"][name] = f"{type(exc).__name__}: {exc}"[:2000]
                        print("WARM FAIL", shape.name, t, name, exc, flush=True)
                tune = row.get("triton")
                if tune is None and any(n in live for n in ("triton_tuned", "triton_fc2")):
                    t0 = time.time()
                    shipped, fc1, fc2, rows = select_triton(shape, t, live["triton_shipped"], a.reps)
                    tune = row["triton"] = dict(shipped=shipped, fc1=fc1, fc2=fc2, search_s=time.time() - t0)
                    write(out / f"tuning_{shape.name}_t{t}.json.gz", rows)
                graphs, outputs = {}, {}
                for name, arm in live.items():
                    try:
                        graphs[name], outputs[name] = capture(shape, name, arm, tune)
                    except Exception as exc:
                        row["warm_errors"][name] = f"capture: {type(exc).__name__}: {exc}"[:2000]
                        print("CAPTURE FAIL", shape.name, t, name, exc, flush=True)
                inp.load(*groups[0])
                ref = A.reference(shape, w13, w2, *groups[0])
                for name, g in graphs.items():
                    g.replay()
                    torch.cuda.synchronize()
                    row["checks"][name] = check(outputs[name], ref, name)
                for gi, grp in enumerate(groups):
                    inp.load(*grp)
                    s = paired(graphs, seed=7000 + 100 * gi + t + b, rounds=a.rounds)
                    for name, v in s.items():
                        key = f"{name}#b{b}" if b and name == "triton_shipped" else name
                        row["samples"].setdefault(key, []).append(v)
                active = [len(set(ids.flatten().tolist())) for _, _, ids in groups]
                row["active_experts"] = active
                summary = {
                    n: statistics.median(statistics.median(g["event"]) for g in v)
                    for n, v in row["samples"].items()
                }
                print("RESULT", shape.name, f"T={t}", {k: round(v, 2) for k, v in summary.items()},
                      {k: c["passed"] for k, c in row["checks"].items()}, flush=True)
                del graphs, outputs
            torch.cuda.empty_cache()
            write(out / f"{shape.name}.json.gz", result)
        del built
        torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", choices=("vllm", "fi"), required=True)
    p.add_argument("--shapes", nargs="+", default=list(SHAPES))
    p.add_argument("--tokens", nargs="+", type=int, default=list(TOKENS))
    p.add_argument("--arms", nargs="+")
    p.add_argument("--groups", type=int, default=5)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--no-ceiling", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    wanted = a.arms or (A.VLLM_ARMS if a.image == "vllm" else ("triton_shipped", *A.FI_ARMS))
    if not torch.cuda.get_device_capability() == (9, 0):
        wanted = [w for w in wanted if not w.startswith(("cutedsl", "colonels"))]
    info = manifest()
    write(a.out / "manifest.json", dict(info, args=vars(a), arms=list(wanted)))
    print("device", info["device"], info["packages"], flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    A.init()
    if not a.no_ceiling:
        write(a.out / "ceiling.json", ceiling(CEILING_MB))
    with torch.inference_mode():
        for name in a.shapes:
            t0 = time.time()
            run_shape(SHAPES[name], wanted, a, a.out)
            print("shape done", name, round(time.time() - t0), "s", flush=True)
    write(a.out / "done.json", dict(finished=time.time()))


if __name__ == "__main__":
    main()
