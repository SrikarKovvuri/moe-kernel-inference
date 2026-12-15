"""Warmed CUDA timelines and compiler artifacts; never ordinary latency evidence."""

import bootstrap  # noqa: F401

# isort: split

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights
from phasemoe.triton_backend import KernelConfig, moe_triton, prepare, project_gate_up

from common import Record, errors, setup
from diagnostic_kernels import instrumented_full, launch_combine, launch_down, launch_split
from workloads import describe, make_route


def timeline_summary(path, iterations):
    events = json.loads(path.read_text())["traceEvents"]
    kernels = sorted([e for e in events if e.get("cat") == "kernel"], key=lambda e: e["ts"])
    runtimes = [e for e in events if e.get("cat") == "cuda_runtime"]
    copies = [e for e in events if e.get("cat") in ("gpu_memcpy", "gpu_memset")]
    names = Counter(e["name"] for e in kernels)
    total = sum(e["dur"] for e in kernels)
    span = max(e["ts"] + e["dur"] for e in kernels) - kernels[0]["ts"] if kernels else 0
    gaps = [max(0, b["ts"] - a["ts"] - a["dur"]) for a, b in zip(kernels, kernels[1:])]
    return {"iterations": iterations, "kernel_count": len(kernels),
            "kernels_per_call": len(kernels) / iterations, "kernel_name_counts": dict(names),
            "kernel_duration_sum_us": total, "timeline_span_us": span,
            "serial_stream_busy_fraction": total / span if span else None,
            "interkernel_gaps_us": gaps,
            "runtime_name_counts": dict(Counter(e["name"] for e in runtimes)),
            "runtime_duration_us": {name: sum(e["dur"] for e in runtimes if e["name"] == name)
                                    for name in set(e["name"] for e in runtimes)},
            "copies_and_memsets": [{k: e.get(k) for k in ("name", "cat", "dur", "args")} for e in copies],
            "kernels": [{k: e.get(k) for k in ("name", "ts", "dur", "args")} for e in kernels],
            "warning": "Profiler overhead affects timings; busy fraction is not SM occupancy/utilization"}


def compiled_record(compiled, path):
    # PTX is virtual assembly, not dynamic executed instruction counts or SASS.
    ptx = compiled.asm["ptx"]
    path.write_text(ptx, encoding="utf-8")
    meta = compiled.metadata._asdict()
    meta = {k: v if isinstance(v, (str, int, float, bool, list, tuple, type(None))) else str(v)
            for k, v in meta.items()}
    patterns = {"mma": r"\bmma\.sync", "fp32_fma": r"\bfma\.[^\s;]*f32",
                "fp32_mul": r"\bmul\.[^\s;]*f32", "shuffle": r"\bshfl\.",
                "barrier": r"\bbar\.sync", "global_load": r"\bld\.global",
                "global_store": r"\bst\.global", "shared_load": r"\bld\.shared",
                "shared_store": r"\bst\.shared", "local_load": r"\bld\.local",
                "local_store": r"\bst\.local", "atomic": r"\batom\."}
    return {"metadata": meta, "registers_per_thread": compiled.n_regs,
            "spill_count_reported_by_triton": compiled.n_spills,
            "static_ptx_instruction_patterns": {k: len(re.findall(p, ptx)) for k, p in patterns.items()},
            "ptx_path": str(path.resolve().relative_to(bootstrap.ROOT)),
            "meaning": "Static compiler evidence; no measured DRAM/cache/warp-stall counters"}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=3)
    args = p.parse_args()
    setup()
    record = Record(args.output, "pytorch_timeline_and_ptx", {"iterations": args.iterations})
    config, cfg = MoEConfig(), KernelConfig()
    weights = ExpertWeights.random(config, seed=1, dtype=torch.bfloat16, device="cuda")
    folder = args.output.parent
    record.data.update(config=asdict(config), kernel_config=asdict(cfg),
                       profiler="PyTorch CPU+CUDA/CUPTI", unavailable=["Nsight Systems", "Nsight Compute"])
    for tokens, kind in [(1, "balanced"), (8, "mix_32"), (512, "balanced")]:
        route_cpu = make_route(config, tokens, kind)
        route = route_cpu.to("cuda")
        x = torch.randn(tokens, config.hidden_size, generator=torch.Generator().manual_seed(2)).cuda().bfloat16()
        for strategy in ("grouped", "hybrid", "fused"):
            fn = partial(instrumented_full, x, weights, route, cfg, strategy, annotations=True)
            expected = moe_triton(x, weights, route, strategy=strategy)
            if not errors(fn(), expected)["passed"]:
                raise RuntimeError("Instrumented pipeline differs from original")
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True, profile_memory=True,
            ) as prof:
                for _ in range(args.iterations):
                    with torch.profiler.record_function(f"expert_block_{strategy}"):
                        fn()
                torch.cuda.synchronize()
            trace = folder / f"T{tokens}-{kind}-{strategy}.trace.json"
            if trace.exists():
                raise FileExistsError(trace)
            prof.export_chrome_trace(str(trace))
            row = {"tokens": tokens, "workload": kind, "strategy": strategy,
                   "occupancy": describe(route_cpu), "trace": str(trace.resolve().relative_to(bootstrap.ROOT)),
                   "allocated_before_bytes": allocated,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "reserved_bytes": torch.cuda.memory_reserved(),
                   "timeline": timeline_summary(trace, args.iterations)}
            record.data["rows"].append(row)
            record.save()
            print(f"profile T={tokens} {strategy}: {row['timeline']['kernels_per_call']} kernels/call", flush=True)
    # Dump compiled kernels for the same H/I/E/config and mixed occupancy.
    route = make_route(config, 8, "mix_32").to("cuda")
    x = torch.randn(8, config.hidden_size, generator=torch.Generator().manual_seed(2)).cuda().bfloat16()
    packed, ends = prepare(route, cfg)
    hidden = project_gate_up(x, weights, route, packed, ends, cfg)
    projected, grouped = launch_down(hidden, weights, route, packed, ends, cfg)
    _, heavy = launch_down(hidden, weights, route, packed, ends, cfg, threshold=1)
    _, combine_grouped = launch_combine(hidden, weights, projected, route, packed, cfg)
    _, combine_hybrid = launch_combine(hidden, weights, projected, route, packed, cfg, threshold=1)
    _, combine_fused = launch_combine(hidden, weights, projected, route, packed, cfg, threshold=1, all_fused=True)
    _, split = launch_split(hidden, weights, route, packed, cfg)
    record.data["compiled"] = {name: compiled_record(kernel, folder / (name + ".ptx"))
                               for name, kernel in [("down_grouped", grouped), ("down_heavy", heavy),
                                                    ("combine_grouped", combine_grouped),
                                                    ("combine_hybrid", combine_hybrid),
                                                    ("combine_fused", combine_fused), ("gemv_split", split)]}
    record.finish()


if __name__ == "__main__":
    main()
