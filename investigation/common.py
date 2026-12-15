"""Independent audit math, provenance, and paired randomized measurement."""

import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

import bootstrap


def utc():
    return datetime.now(timezone.utc).isoformat()


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=20, cwd=bootstrap.ROOT)
        return {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": str(exc)}


def telemetry():
    query = "name,pstate,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu,utilization.memory"
    return {"utc": utc(), "query": query, **command([
        "nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"
    ])}


class Record:
    """Checkpoint this run only; refuse pre-existing results, including failed runs."""

    def __init__(self, path, kind, args):
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(f"Refusing to overwrite {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sources = list((bootstrap.ROOT / "investigation").rglob("*.py"))
        sources += list((bootstrap.HISTORICAL / "phasemoe").glob("*.py"))
        self.data = {
            "kind": kind, "status": "running", "started_at_utc": utc(),
            "argv": sys.argv, "arguments": args, "git_head": command(["git", "rev-parse", "HEAD"]),
            "git_status": command(["git", "status", "--porcelain"]),
            "source_sha256_lf": {str(p.relative_to(bootstrap.ROOT)): hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sorted(sources)},
            "environment_file": os.environ.get("PHASEMOE_INVESTIGATION_ENVIRONMENT", "investigation/environment/local.json"),
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "gpu_before": telemetry(), "rows": [],
        }
        self.save()

    def save(self):
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def finish(self):
        self.data.update(status="complete", ended_at_utc=utc(), gpu_after=telemetry())
        self.save()


def setup():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if torch.is_autocast_enabled("cuda"):
        raise RuntimeError("Run diagnostics with autocast disabled")


@torch.inference_mode()
def independent_reference(x, weights, routing, *, rounded=False, double=False):
    """Independent F.linear implementation, no historical packing or oracle code.

    Routes are grouped using CPU Python lists, outputs stored by token/slot, and
    summed in slot order. The unrounded FP32/FP64 version is the mathematical
    oracle. The rounded version emulates the historical BF16 storage boundaries.
    This function is NEVER timed as an optimization competitor.
    """
    dtype = torch.float64 if double else torch.float32
    ids = routing.expert_ids.cpu().tolist()
    slots = torch.zeros((len(ids), routing.top_k, x.shape[1]), device=x.device, dtype=dtype)
    with torch.autocast(device_type=x.device.type, enabled=False):
        for e in range(routing.num_experts):
            pairs = [(t, s) for t, row in enumerate(ids) for s, eid in enumerate(row) if eid == e]
            if not pairs:
                continue
            ts, ss = zip(*pairs)
            ts = torch.tensor(ts, device=x.device)
            ss = torch.tensor(ss, device=x.device)
            g = F.linear(x[ts].to(dtype), weights.gate[e].to(dtype).T)
            u = F.linear(x[ts].to(dtype), weights.up[e].to(dtype).T)
            if rounded:
                g, u = g.to(x.dtype).to(dtype), u.to(x.dtype).to(dtype)
            hidden = F.silu(g) * u
            if rounded:
                hidden = hidden.to(x.dtype).to(dtype)
            z = F.linear(hidden, weights.down[e].to(dtype).T)
            if rounded:
                z = z.to(x.dtype).to(dtype)
            slots[ts, ss] = z * routing.weights[ts, ss, None].to(dtype)
        out = torch.zeros_like(x, dtype=dtype)
        for s in range(routing.top_k):
            out += slots[:, s]
        return out.to(x.dtype) if rounded else out


def errors(actual, expected, *, atol=0.02, rtol=0.03):
    a, b = actual.double(), expected.double()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return {"passed": False, "finite": False,
                "nonfinite_actual": int((~torch.isfinite(a)).sum()),
                "nonfinite_reference": int((~torch.isfinite(b)).sum())}
    d = (a - b).abs()
    denom = torch.linalg.vector_norm(b)
    cosine = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)) if a.numel() else 1.0
    if a.numel() and not bool(a.any()) and not bool(b.any()):
        cosine = 1.0
    rel_l2 = float(torch.linalg.vector_norm(a - b) / denom.clamp_min(1e-12))
    return {"passed": bool((d <= atol + rtol * b.abs()).all()) and rel_l2 <= 0.01,
            "finite": True, "nonfinite_actual": 0, "nonfinite_reference": 0,
            "atol": atol, "rtol": rtol, "relative_l2_limit": 0.01,
            "max_abs": float(d.max()) if d.numel() else 0.0,
            "mean_abs": float(d.mean()) if d.numel() else 0.0,
            "rmse": float(d.square().mean().sqrt()) if d.numel() else 0.0,
            "relative_l2": rel_l2, "cosine_similarity": cosine,
            "max_relative_denominator_floor_1e-4": float((d / b.abs().clamp_min(1e-4)).max()) if d.numel() else 0.0,
            "fraction_outside_element_tolerance": float((d > atol + rtol * b.abs()).double().mean()) if d.numel() else 0.0}


def summary(values):
    ordered = sorted(values)

    def q(p):
        pos = p * (len(ordered) - 1)
        lo = int(pos)
        return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (pos - lo)

    return {"median_ms": statistics.median(values), "mean_ms": statistics.mean(values),
            "stddev_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
            "p10_ms": q(.1), "p90_ms": q(.9), "p95_ms": q(.95), "p99_ms": q(.99),
            "min_ms": min(values), "max_ms": max(values), "samples_ms": values}


@torch.inference_mode()
def paired_measure(functions, *, warmup=20, repetitions=100, seed=0):
    """One warmed call per strategy per randomized round, paired event/wall clocks."""
    cold = {}
    for name, fn in functions.items():
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        cold[name] = (time.perf_counter_ns() - t) / 1e6
    for _ in range(warmup):
        for fn in functions.values():
            fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    samples = {k: {"event": [], "wall": []} for k in functions}
    orders = []
    rng = random.Random(seed)
    for _ in range(repetitions):
        order = list(functions)
        rng.shuffle(order)
        orders.append(order)
        for name in order:
            t = time.perf_counter_ns()
            start.record()
            functions[name]()
            end.record()
            end.synchronize()
            samples[name]["wall"].append((time.perf_counter_ns() - t) / 1e6)
            samples[name]["event"].append(start.elapsed_time(end))
    return {"warmup": warmup, "repetitions": repetitions, "seed": seed,
            "mode": "eager_randomized_rounds", "cuda_graphs": False,
            "first_invocation_wall_ms": cold,
            "first_invocation_note": "May include disk-cache compilation/loading; not guaranteed fresh JIT",
            "round_orders": orders,
            "strategies": {name: {k: summary(v) for k, v in clocks.items()} for name, clocks in samples.items()}}


class TelemetryLog:
    def __init__(self, output):
        self.path = Path(output)
        self.process = None

    def __enter__(self):
        self.stream = self.path.open("x", encoding="utf-8")
        query = "timestamp,pstate,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu,utilization.memory"
        try:
            self.process = subprocess.Popen(["nvidia-smi", "--query-gpu=" + query,
                                             "--format=csv", "--loop-ms=1000"],
                                            stdout=self.stream, stderr=subprocess.STDOUT)
        except OSError as exc:
            self.stream.write(str(exc))
        return self

    def __exit__(self, *args):
        if self.process:
            self.process.terminate()
            self.process.wait(timeout=10)
        self.stream.close()
