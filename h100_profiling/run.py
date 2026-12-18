"""Expert-block sweep: ceiling, router, Triton tile selection, checks and paired timing.

python -m h100_profiling.run --image vllm --shapes olmoe --out /out/vllm-olmoe
"""

import argparse
import gzip
import importlib.metadata as md
import json
import random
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


def large(shape):
    return shape.layer_bytes >= 10e9


def batches(shape, wanted, image="vllm"):
    """DeepSeek-V3's 22.5 GB layer cannot hold every weight layout at once. In the
    FlashInfer image its base weights stay on the host and CuTeDSL anchors both batches."""
    if not large(shape):
        return [list(wanted)]
    if image == "fi":
        fi = [a for a in wanted if not a.startswith("triton")]
        first = [a for a in fi if a != "frost"]
        second = [a for a in ("cutedsl", "frost") if a in fi] if "frost" in fi else []
        return [b for b in (first, second) if b]
    first = [a for a in wanted if a.startswith(("triton", "cutedsl"))]
    rest = [a for a in wanted if a not in first]
    return [first, ["triton_shipped", *rest]] if rest else [first]


def build(shape, names, w13, w2, inp):
    out, notes = {}, {}
    triton = pack = None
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
            elif name == "flashinfer_frost":
                # Needs vllm-flashinfer-frost.patch; VLLM_FLASHINFER_FROST_MAX_TOKENS sets its cutoff.
                out[name] = A.VllmArm(*A.vllm_layer(shape, "FLASHINFER_FROST", w13, w2), inp, autotune=True)
            elif name == "fp8_triton":
                out[name] = A.Fp8Arm(shape, w13, w2, inp)
            elif name in A.COLONELS_VARIANTS:
                if pack is None:
                    pack = A.colonels_weights(shape, w13, w2)
                if name == "colonels_copy" and "colonels" in out:
                    base = out["colonels"]
                    out[name] = A.FiArm(shape, base.layer, pack, inp, base.kernel + "+copy", copy=True)
                else:
                    out[name] = A.colonels_arm(shape, pack, inp, name.partition("_")[2] or "auto")
            elif name == "frost":
                out[name] = A.frost_arm(shape, w13, w2, inp)
            elif name in A.FROST_IL_ARMS:
                if "cutedsl" not in out:
                    raise ValueError("frost_il shares the cutedsl arm's weights; list it first")
                before = torch.cuda.memory_allocated()
                arm = A.frost_il_arm(shape, out["cutedsl"].ex, inp, inplace=name.endswith("_out"))
                arm.alloc_delta = torch.cuda.memory_allocated() - before
                out[name] = arm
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


def repeat(g, out, n):
    """Replays one graph on unchanged inputs and compares every output bit."""
    torch.cuda.synchronize()
    first = out.clone()
    same, worst = 0, 0.0
    for _ in range(n):
        g.replay()
        torch.cuda.synchronize()
        same += bool(torch.equal(out, first))
        worst = max(worst, (out.float() - first.float()).abs().max().item())
    return dict(n=n, identical=same, max_abs_diff=worst, max_abs=first.float().abs().max().item())


def tactics(built):
    """Kernel choices after warm-up: MoELayer winners, plus FlashInfer's autotuner cache."""
    out = {n: arm.winners() for n, arm in built.items() if hasattr(arm, "winners")}
    try:
        from flashinfer.autotuner import AutoTuner

        cache = AutoTuner.get().profiling_cache
        out["autotuner"] = {str(k)[:600]: str(v)[:400] for k, v in cache.items()}
    except Exception as exc:
        out["autotuner"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


FMA_TACTICS = [("ffma", a, b) for a in (1, 2, 4, 8) for b in (1, 2, 4, 8)]


def bitwise(built, inp, cases):
    """Every Frost FMA tactic on the canonical pack and on the CuTeDSL layer's own
    interleaved tensors, compared bit for bit on each routing case."""
    from flashinfer.fused_moe import MoEActivationPack

    base, il, cute = built.get("frost"), built.get("frost_il"), built.get("cutedsl")
    if base is None or il is None:
        return None
    rb, ri = base.layer.runners[0], il.layer.runners[0]
    act = MoEActivationPack(inp.x, None, inp.ids, inp.w)
    a, b = rb.pack_inputs(act, base.weights), ri.pack_inputs(act, il.weights)
    res = dict(
        valid_tactics=[str(t) for t in ri.get_valid_tactics(b, None)],
        shared_w13=b[3].data_ptr() == cute.ex.w13_weight.data_ptr(),
        shared_w2=b[4].data_ptr() == cute.ex.w2_weight.data_ptr(),
        alloc_delta={n: built[n].alloc_delta for n in A.FROST_IL_ARMS if n in built},
        compared=0, identical=0, mismatched=[],
    )
    for c, case in enumerate(cases):
        inp.load(*case)
        for tactic in FMA_TACTICS:
            ref = rb.forward(a, tactic).clone()
            got = ri.forward(b, tactic)
            res["compared"] += 1
            if torch.equal(got, ref):
                res["identical"] += 1
            else:
                diff = (got.float() - ref.float()).abs().max().item()
                res["mismatched"].append(dict(case=c, tactic=str(tactic), max_abs_diff=diff))
    out_arm = built.get("frost_il_out")
    if out_arm is not None:
        y = out_arm()
        res["output_in_place"] = y.data_ptr() == out_arm.buffers[inp.x.shape[0]].data_ptr()
    torch.cuda.synchronize()
    return res


def pinned(built, inp, groups, seed, rounds):
    """Stock Frost and Frost on the CuTeDSL layer's own tensors, both forced to each
    tactic either arm's autotuner picked at this token count, timed paired."""
    from flashinfer.fused_moe import MoEActivationPack

    base, il = built.get("frost"), built.get("frost_il")
    if base is None or il is None:
        return None
    prefix = f"({inp.x.shape[0]},"
    picked = {str(tac): tac for arm in (base, il)
              for key, (_, tac) in arm.layer._winners.items() if str(key).startswith(prefix)}
    act = MoEActivationPack(inp.x, None, inp.ids, inp.w)
    graphs = {}
    for label, tac in sorted(picked.items()):
        for name, arm in (("frost", base), ("frost_il", il)):
            runner = arm.layer.runners[0]
            graphs[f"{name}@{label}"], _ = graph(
                lambda r=runner, w=arm.weights, tac=tac: r.forward(r.pack_inputs(act, w), tac))
    res = dict(tactics=sorted(picked), samples={})
    for gi, grp in enumerate(groups):
        inp.load(*grp)
        for name, v in paired(graphs, seed=seed + 100 * gi, rounds=rounds).items():
            res["samples"].setdefault(name, []).append(v)
    return res


def checks(shape, w13, w2, case, graphs, outputs, inp):
    inp.load(*case)
    ref = A.reference(shape, w13, w2, *case)
    res = {}
    for name, g in graphs.items():
        g.replay()
        torch.cuda.synchronize()
        res[name] = check(outputs[name], ref, name)
    return res


def real_groups(cases):
    """Held-out prompt groups at steps 16/64/128, plus their step-1 batches as a
    high-overlap stress group (synchronized prefill-adjacent tokens share experts)."""
    held = [c for c in cases if c["split"] == "heldout"]
    groups = {f"g{g}": [c for c in held if c["group"] == g and c["step"] != 1]
              for g in sorted({c["group"] for c in held})}
    groups["step1"] = [c for c in held if c["step"] == 1]
    return groups


def run_real(shape, t, graphs, outputs, inp, w13, w2, a):
    from .shapes import case_routing, real_cases

    data = real_cases()
    res = dict(source=data["source"], source_sha256=data["source_sha256"], groups={}, samples={})
    for gi, (gname, pool) in enumerate(real_groups(data["cases"]).items()):
        rng = random.Random(9000 + 100 * gi + t)
        picks = [pool[rng.randrange(len(pool))] for _ in range(a.real_rounds)]
        loads = [case_routing(shape, c["ids"], t, seed=9500 + 100 * gi + r) for r, c in enumerate(picks)]
        res["groups"][gname] = dict(
            cases=[(c["layer"], c["step"], c["group"]) for c in picks],
            active=[len(set(ids.flatten().tolist())) for _, _, ids in loads],
            checks=checks(shape, w13, w2, loads[0], graphs, outputs, inp),
        )
        s = paired(graphs, seed=7500 + 100 * gi + t, rounds=a.real_rounds, before=lambda r: inp.load(*loads[r]))
        for name, v in s.items():
            res["samples"].setdefault(name, []).append(v)
    return res


def run_overlap(shape, t, graphs, outputs, inp, w13, w2, a):
    from .shapes import overlap_levels, overlap_routing

    res = {}
    for d in overlap_levels(shape, t):
        loads = [overlap_routing(shape, t, d, seed=5000 + 1000 * v + 10 * d + t) for v in range(a.overlap_variants)]
        res[str(d)] = dict(
            checks=checks(shape, w13, w2, loads[0], graphs, outputs, inp),
            samples=paired(graphs, seed=8000 + 10 * d + t, rounds=a.overlap_rounds,
                           before=lambda r: inp.load(*loads[r % len(loads)])),
        )
    return res


def run_shape(shape, wanted, a, out):
    w13, w2 = weights(shape)
    host = a.image == "fi" and large(shape)
    if host:
        w13, w2 = w13.cpu(), w2.cpu()
        torch.cuda.empty_cache()
    result = dict(shape=shape.__dict__, arms=list(wanted), tokens={}, notes={}, host_weights=host)
    seen = set()
    for b, names in enumerate(batches(shape, wanted, a.image)):
        inputs = {t: A.Inputs(shape, t) for t in a.tokens}
        built, notes = build(shape, names, w13, w2, inputs[a.tokens[0]])
        result["notes"].update(notes)
        result.setdefault("kernels", {}).update({n: arm.kernel for n, arm in built.items()})
        keys = {n: f"{n}#b{b}" if n in seen else n for n in names}
        seen.update(names)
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
                if "tactics" in a.scenarios:
                    row.setdefault("tactics", {})[f"b{b}"] = tactics(built)
                for name, c in checks(shape, w13, w2, groups[0], graphs, outputs, inp).items():
                    row["checks"][keys[name]] = c
                if "determinism" in a.scenarios:
                    for name, g in graphs.items():
                        row.setdefault("determinism", {})[keys[name]] = repeat(g, outputs[name], a.repeats)
                if "bitwise" in a.scenarios:
                    bw = bitwise(built, inp, [dev, *groups])
                    row.setdefault("bitwise", {})[f"b{b}"] = bw
                    print("BITWISE", shape.name, f"T={t}",
                          {k: v for k, v in (bw or {}).items() if k != "valid_tactics"}, flush=True)
                if "uniform" in a.scenarios:
                    for gi, grp in enumerate(groups):
                        inp.load(*grp)
                        s = paired(graphs, seed=7000 + 100 * gi + t + b, rounds=a.rounds)
                        for name, v in s.items():
                            row["samples"].setdefault(keys[name], []).append(v)
                    active = [len(set(ids.flatten().tolist())) for _, _, ids in groups]
                    row["active_experts"] = active
                if "pinned" in a.scenarios:
                    pin = pinned(built, inp, groups, seed=9700 + t + b, rounds=a.rounds)
                    row.setdefault("pinned", {})[f"b{b}"] = pin
                    print("PINNED", shape.name, f"T={t}", (pin or {}).get("tactics"), flush=True)
                if "real" in a.scenarios and shape.name == "qwen35" and t <= 8:
                    row.setdefault("real", {})[f"b{b}"] = run_real(shape, t, graphs, outputs, inp, w13, w2, a)
                if "overlap" in a.scenarios and t in a.overlap_tokens:
                    row.setdefault("overlap", {})[f"b{b}"] = run_overlap(shape, t, graphs, outputs, inp, w13, w2, a)
                summary = {
                    n: statistics.median(statistics.median(g["event"]) for g in v)
                    for n, v in row["samples"].items()
                }
                print("RESULT", shape.name, f"T={t}", {k: round(v, 2) for k, v in summary.items()},
                      {k: c["passed"] for k, c in row["checks"].items()}, flush=True)
                del graphs, outputs, live
            torch.cuda.empty_cache()
            write(out / f"{shape.name}.json.gz", result)
        built = arm = g = None
        A.release()
        result.setdefault("allocated_after_batch_gb", []).append(round(torch.cuda.memory_allocated() / 1e9, 2))
        print("allocated after batch", b, result["allocated_after_batch_gb"][-1], "GB", flush=True)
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
    p.add_argument("--scenarios", nargs="+", default=["uniform"],
                   choices=("uniform", "determinism", "tactics", "real", "overlap", "bitwise", "pinned"))
    p.add_argument("--real-rounds", type=int, default=50)
    p.add_argument("--overlap-tokens", nargs="+", type=int, default=[2, 8, 16])
    p.add_argument("--overlap-rounds", type=int, default=30)
    p.add_argument("--overlap-variants", type=int, default=10)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    wanted = a.arms or (A.VLLM_ARMS if a.image == "vllm" else ("triton_shipped", *A.FI_ARMS))
    if not torch.cuda.get_device_capability() == (9, 0):
        wanted = [w for w in wanted if not w.startswith(("cutedsl", "colonels", "frost"))]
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
