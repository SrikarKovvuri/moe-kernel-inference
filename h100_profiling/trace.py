"""Kernel timelines (Nsight Systems) and counters (Nsight Compute) for the expert block.

Orchestrator:  python -m h100_profiling.trace --shapes olmoe --out DIR
Targets run under the profilers and never profile layer construction or autotuning.
"""

import argparse
import csv
import json
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path

NSYS_TOKENS = (1, 2, 8)
NCU_TOKENS = (1, 2)
NCU_ARMS = ("cutedsl", "triton_shipped")
NSYS_ARMS = ("cutedsl", "cutedsl_fused_finalize", "cutlass", "triton_shipped", "triton_swapab", "fp8_triton")
FLUSH = "_read"
NCU_METRICS = (
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "launch__grid_size",
    "launch__block_size",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic",
    "launch__waves_per_multiprocessor",
)


def _arms(shape, names, tokens):
    import torch

    from . import arms as A
    from .run import build
    from .shapes import routing, weights

    A.init()
    w13, w2 = weights(shape)
    inp = A.Inputs(shape, tokens[0])
    built, notes = build(shape, names, w13, w2, inp)
    per_t = {}
    for t in tokens:
        per_t[t] = A.Inputs(shape, t)
        per_t[t].load(*routing(shape, t, seed=2000 + t))
        for name, arm in list(built.items()):
            arm.inp = per_t[t]
            try:
                with A.context(t):
                    if name.startswith("triton"):
                        with A.triton_variant(shape):
                            arm.warm()
                    else:
                        arm.warm()
            except Exception as exc:
                notes[name] = f"warm: {exc}"[:500]
                built.pop(name)
    torch.cuda.synchronize()
    return built, per_t, notes


def _ctx(shape, name, arm):
    from . import arms as A

    if name == "triton_swapab":
        return A.triton_variant(shape, swapab=True)
    if name.startswith("triton"):
        return A.triton_variant(shape)
    return arm.capture()


def target_nsys(shape, out, reps=20):
    import torch
    import torch.cuda.nvtx as nvtx

    from . import arms as A
    from .timing import flush, graph

    built, per_t, notes = _arms(shape, NSYS_ARMS, NSYS_TOKENS)
    graphs = {}
    for t in NSYS_TOKENS:
        for name, arm in built.items():
            arm.inp = per_t[t]
            with A.context(t), _ctx(shape, name, arm):
                graphs[name, t] = graph(arm)[0]
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for (name, t), g in graphs.items():
        nvtx.range_push(f"{name}|{t}")
        for _ in range(reps):
            flush()
            g.replay()
            torch.cuda.synchronize()
        nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
    (out / f"nsys_{shape.name}_notes.json").write_text(json.dumps(notes, indent=1))


def target_ncu(shape, arm_name, out):
    import torch
    import torch.cuda.nvtx as nvtx

    from . import arms as A

    built, per_t, notes = _arms(shape, (arm_name,), NCU_TOKENS)
    order = []
    for t in NCU_TOKENS:
        if arm_name not in built:
            break
        arm = built[arm_name]
        arm.inp = per_t[t]
        with A.context(t), _ctx(shape, arm_name, arm):
            arm()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            nvtx.range_push(f"{arm_name}|{t}")
            arm()
            torch.cuda.synchronize()
            nvtx.range_pop()
            torch.cuda.cudart().cudaProfilerStop()
        order.append(t)
    (out / f"ncu_{shape.name}_{arm_name}.json").write_text(json.dumps(dict(order=order, notes=notes)))


def parse_nsys(sqlite_path):
    db = sqlite3.connect(sqlite_path)
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    kernels = db.execute(
        "SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ).fetchall()
    ranges = db.execute(
        "SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)) "
        "FROM NVTX_EVENTS WHERE end IS NOT NULL AND eventType = 59"
    ).fetchall()
    rows = []
    for r0, r1, label in ranges:
        if not label or "|" not in label:
            continue
        arm, t = label.split("|")
        inside = [(s, e, strings.get(n, str(n))) for s, e, n in kernels if r0 <= s <= r1]
        replays, cur = [], None
        for s, e, name in inside:
            if FLUSH in name:
                cur = []
                replays.append(cur)
            elif cur is not None:
                cur.append((s, e, name))
        replays = [r for r in replays if r]
        if not replays:
            continue
        span = [(r[-1][1] - r[0][0]) / 1e3 for r in replays]
        busy = [sum(e - s for s, e, _ in r) / 1e3 for r in replays]
        per_kernel = {}
        for r in replays:
            for i, (s, e, name) in enumerate(r):
                per_kernel.setdefault((i, name), []).append((e - s) / 1e3)
        rows.append(
            dict(
                arm=arm, tokens=int(t), replays=len(replays), kernels=len(replays[0]),
                span_us=statistics.median(span), busy_us=statistics.median(busy),
                gap_us=statistics.median(s - b for s, b in zip(span, busy)),
                per_kernel=[dict(pos=i, name=n[:160], us=statistics.median(v))
                            for (i, n), v in sorted(per_kernel.items())],
            )
        )
    return rows


def run(cmd, log, timeout):
    print("RUN", " ".join(map(str, cmd)), flush=True)
    with open(log, "w") as f:
        try:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def orchestrate(shapes, out):
    nsys, ncu = shutil.which("nsys"), shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    status = dict(nsys=nsys, ncu=ncu, runs=[])
    me = [sys.executable, "-u", "-m", "h100_profiling.trace"]
    for s in shapes:
        t0 = time.time()
        if nsys:
            rep = out / f"nsys_{s}"
            rc = run([nsys, "profile", "-t", "cuda,nvtx", "-s", "none", "--cpuctxsw=none",
                      "--cuda-graph-trace=node",
                      "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "-f", "true",
                      "-o", rep, *me, "--target", "nsys", "--shapes", s, "--out", out],
                     out / f"nsys_{s}.log", 1500)
            status["runs"].append(dict(shape=s, tool="nsys", rc=rc, s=time.time() - t0))
            if rc == 0:
                subprocess.run([nsys, "export", "--type", "sqlite", "-f", "true", "-o",
                                f"{rep}.sqlite", f"{rep}.nsys-rep"], check=False)
                try:
                    (out / f"nsys_{s}.json").write_text(json.dumps(parse_nsys(f"{rep}.sqlite"), indent=1))
                except Exception as exc:
                    status["runs"][-1]["parse_error"] = repr(exc)
        for arm in NCU_ARMS:
            t1 = time.time()
            rep = out / f"ncu_{s}_{arm}"
            # Modal's sandbox cannot lock clocks; counters are read at boost clocks.
            rc = run([ncu, "--set", "full", "--cache-control", "all", "--clock-control", "none",
                      "--profile-from-start", "off", "--nvtx", "-c", "60", "-f", "-o", rep,
                      *me, "--target", "ncu", "--shapes", s, "--arm", arm, "--out", out],
                     out / f"ncu_{s}_{arm}.log", 900)
            status["runs"].append(dict(shape=s, tool="ncu", arm=arm, rc=rc, s=time.time() - t1))
            if rc == 0:
                with open(out / f"ncu_{s}_{arm}.csv", "w") as f:
                    subprocess.run([ncu, "--import", f"{rep}.ncu-rep", "--csv", "--page", "raw",
                                    "--print-nvtx-rename", "none", "--metrics", ",".join(NCU_METRICS)],
                                   stdout=f, check=False)
        (out / "trace_status.json").write_text(json.dumps(status, indent=1, default=str))
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shapes", nargs="+", required=True)
    p.add_argument("--target", choices=("nsys", "ncu"))
    p.add_argument("--arm")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.target:
        import torch

        from .shapes import SHAPES

        with torch.inference_mode():
            for s in a.shapes:
                if a.target == "nsys":
                    target_nsys(SHAPES[s], a.out)
                else:
                    target_ncu(SHAPES[s], a.arm, a.out)
        return
    from .run import manifest

    (a.out / "manifest.json").write_text(json.dumps(manifest(), indent=1, default=str))
    print(json.dumps(orchestrate(a.shapes, a.out), indent=1, default=str))


def csv_rows(path):
    with open(path) as f:
        lines = [ln for ln in f if ln.startswith('"')]
    return list(csv.DictReader(lines))


if __name__ == "__main__":
    main()
