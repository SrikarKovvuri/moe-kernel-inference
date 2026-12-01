"""Split grouped-block latency into GPU work and idle gaps between launches.

Each case is timed eagerly and as a replayed CUDA graph, and the GPU activity of
eager calls is summed from a PyTorch profiler trace. Profiling inflates gaps but
not kernel durations. Under Nsight Systems pass --nsys: it records eager and
graph calls inside one cudaProfilerApi window and skips the PyTorch profiler,
which would compete for CUPTI.
"""

import argparse
import json
import tempfile
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch

from phasemoe.benchmark import environment, gpu_telemetry, measure, write_json
from phasemoe.config import MoEConfig
from phasemoe.grouped import CONFIG, moe_grouped
from phasemoe.reference import ExpertWeights, validate_inputs
from phasemoe.routing import occupancy, synthetic_routing

TRITON_KERNELS = ("_gate_up", "_down", "_reduce")


def make_block(config, tokens, distribution, seed):
    routing = synthetic_routing(config, tokens, distribution, seed).to("cuda")
    weights = ExpertWeights.random(config, seed=seed + 1, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(tokens, config.hidden_size, generator=torch.Generator().manual_seed(seed + 2))
    x = x.to(device="cuda", dtype=torch.bfloat16)
    validate_inputs(x, weights, routing)
    return routing, partial(moe_grouped, x, weights, routing)


def capture(fn):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def gpu_activity(fn, calls):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    busy, ops = defaultdict(float), defaultdict(int)
    for e in events:
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            name = e["name"] if e["name"] in TRITON_KERNELS else "dispatch_and_other"
            busy[name] += e["dur"] / 1000 / calls
            ops[name] += 1
    return {
        "calls": calls,
        "busy_ms_per_call": dict(busy),
        "ops_per_call": {k: v / calls for k, v in ops.items()},
        "total_busy_ms": sum(busy.values()),
        "total_ops_per_call": sum(ops.values()) / calls,
    }


def nsys_window(cases, calls):
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for case in cases:
        runs = [("eager", case["block"])]
        if case["graph"] is not None:
            runs.append(("graph", case["graph"].replay))
        for label, fn in runs:
            torch.cuda.nvtx.range_push(f"T={case['tokens']} {label}")
            for _ in range(calls):
                torch.cuda.nvtx.range_push("call")
                fn()
                torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
    torch.cuda.profiler.stop()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", nargs="+", type=int, default=[1, 8])
    p.add_argument("--distribution", choices=["uniform", "balanced", "skewed"], default="uniform")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repetitions", type=int, default=100)
    p.add_argument("--profile-calls", type=int, default=20)
    p.add_argument("--nsys", action="store_true", help="only record the Nsight Systems window")
    p.add_argument("--output", type=Path, default=Path("runs/overhead/overhead.json"))
    args = p.parse_args(argv)
    if min(args.tokens) < 1 or args.warmup < 0 or min(args.repetitions, args.profile_calls) < 1:
        p.error("tokens/repetitions/profile-calls must be positive; warmup nonnegative")
    if not torch.cuda.is_available():
        p.error("overhead profiling requires CUDA")
    torch.set_num_threads(1)
    config = MoEConfig()
    expert_bytes = config.weight_bytes() // config.num_experts

    cases = []
    for tokens in args.tokens:
        routing, block = make_block(config, tokens, args.distribution, args.seed)
        case = {"tokens": tokens, "routing": routing, "block": block, "expected": block()}
        try:
            case["graph"], case["out"] = capture(block)
            case["graph_error"] = None
        except RuntimeError as exc:
            case.update(graph=None, out=None, graph_error=f"{type(exc).__name__}: {exc}")
            print(f"T={tokens}: CUDA graph capture failed: {case['graph_error']}", flush=True)
        cases.append(case)

    if args.nsys:
        nsys_window(cases, args.profile_calls)
        return None

    report = {
        "schema_version": 1,
        "kind": "overhead_profile",
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment("cuda"),
        "arguments": vars(args) | {"output": str(args.output)},
        "config": asdict(config),
        "kernel_config": asdict(CONFIG),
        "dtype": "torch.bfloat16",
        "backend": "triton_grouped",
        "note": (
            "Synthetic inputs/routes/weights. Idle gaps are the eager CUDA-event median minus "
            "profiled per-call GPU busy time; graph replay reuses one captured block."
        ),
        "cases": [],
    }
    write_json(args.output, report)
    timing = {"device": "cuda", "warmup": args.warmup, "repetitions": args.repetitions}
    for case in cases:
        tokens, graph, out, expected = case["tokens"], case["graph"], case["out"], case["expected"]
        stats = occupancy(case["routing"])
        eager = measure(case["block"], **timing)
        work = gpu_activity(case["block"], args.profile_calls)
        eager_ms, busy_ms = eager["cuda_event"]["median_ms"], work["total_busy_ms"]
        result = {
            "tokens": tokens,
            "distribution": args.distribution,
            "occupancy": stats,
            "weight_bytes_read": stats["active_experts"] * expert_bytes,
            "gpu_telemetry": gpu_telemetry(),
            "eager": eager,
            "gpu_activity": work,
            "graph_error": case["graph_error"],
            "summary_ms": {
                "eager": eager_ms,
                "gpu_busy": busy_ms,
                "idle_gaps_eager": eager_ms - busy_ms,
            },
        }
        graph_text = f"graph failed ({case['graph_error']})"
        if graph is not None:
            replay = measure(graph.replay, **timing)
            graph_ms = replay["cuda_event"]["median_ms"]
            result["graph"] = replay | {"mode": "cuda_graph", "allocation_policy": "captured pool"}
            result["graph_matches_eager"] = bool(torch.equal(out, expected))
            result["graph_max_abs_difference"] = float((out.float() - expected.float()).abs().max())
            result["summary_ms"] |= {"graph": graph_ms, "saved_by_graph": eager_ms - graph_ms}
            graph_text = f"graph {graph_ms:.3f} ms (identical: {result['graph_matches_eager']})"
        report["cases"].append(result)
        write_json(args.output, report)
        busy = work["busy_ms_per_call"]
        gemms = sum(busy.get(k, 0.0) for k in TRITON_KERNELS)
        other = busy.get("dispatch_and_other", 0.0)
        print(
            f"T={tokens} {args.distribution} ({stats['active_experts']} experts): "
            f"eager {eager_ms:.3f} ms | {graph_text} | GPU busy {busy_ms:.3f} ms "
            f"(Triton {gemms:.3f}, dispatch+other {other:.3f}, "
            f"{work['total_ops_per_call']:.0f} GPU ops) | "
            f"idle in eager {eager_ms - busy_ms:.3f} ms",
            flush=True,
        )
    report["status"] = "complete"
    write_json(args.output, report)
    return report


if __name__ == "__main__":
    main()
