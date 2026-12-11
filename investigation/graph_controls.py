"""Fixed-input CUDA Graph controls for isolated diagnostic kernels, not serving results."""

import bootstrap  # noqa: F401

# isort: split

import argparse
from pathlib import Path

import torch
from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights
from phasemoe.triton_backend import KernelConfig

from benchmarks import ablation_functions, workload_cases
from common import Record, TelemetryLog, paired_measure, setup, summary
from workloads import describe


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repetitions", type=int, default=40)
    p.add_argument("--calls-per-graph", type=int, default=4)
    args = p.parse_args()
    if args.calls_per_graph < 1 or args.repetitions < 2:
        p.error("Positive graph calls and at least two repetitions required")
    setup()
    record = Record(args.output, "isolated_graph_controls", vars(args) | {"output": str(args.output)})
    c, cfg = MoEConfig(), KernelConfig()
    w = ExpertWeights.random(c, seed=1, device="cuda", dtype=torch.bfloat16)
    with TelemetryLog(args.output.with_suffix(".telemetry.csv")):
        for seed in (0, 11, 22):
            for name, route_cpu, _ in workload_cases("ablations", c, seed):
                route = route_cpu.to("cuda")
                x = torch.randn(route.num_tokens, c.hidden_size, generator=torch.Generator().manual_seed(seed + 2)).cuda().bfloat16()
                functions, checks = ablation_functions(x, w, route, cfg)
                graphs = {}
                for label, fn in functions.items():
                    for _ in range(10):
                        fn()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        for _ in range(args.calls_per_graph):
                            fn()
                    graphs[label] = graph
                timing = paired_measure({k: g.replay for k, g in graphs.items()},
                                        warmup=10, repetitions=args.repetitions, seed=seed)
                replay = timing["strategies"]
                timing["strategies"] = {k: {clock: summary([v / args.calls_per_graph for v in stats["samples_ms"]])
                                              for clock, stats in clocks.items()}
                                        for k, clocks in replay.items()}
                timing.update(mode="cuda_graph_per_call", cuda_graphs=True,
                              calls_per_graph=args.calls_per_graph, unscaled_replay_timings=replay)
                record.data["rows"].append({"workload": name, "tokens": route.num_tokens,
                                             "seed": seed, "occupancy": describe(route_cpu),
                                             "checks": checks, "timing": timing,
                                             "scope": "fixed resident hidden/weights/routes; preallocated outputs; no metadata/gate/up; repeated graph calls may alter cache state"})
                record.save()
                print(f"graph seed={seed} T={route.num_tokens} {name}: complete", flush=True)
        record.finish()


if __name__ == "__main__":
    main()
