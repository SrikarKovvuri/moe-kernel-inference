"""Bounded tuning followed by frozen-configuration confirmation on new seeds."""

import context

# isort: split

import argparse
import json
import random
from pathlib import Path

import torch
from common import TelemetryLog, paired_measure, telemetry

from kernels import HISTORICAL_CONFIG, catalog, prepare_function
from measure import graph_measure, kernel_resources
from problem import check, homogeneous, reference, weights_for, workload_grid


def attempts(problem):
    candidates = {"historical": {"family": "historical", "config": HISTORICAL_CONFIG},
                  "original_gemv_top1": {"family": "original_gemv_top1", "config": None},
                  "library_bmm": {"family": "library_bmm", "config": None}}
    for family, configs in catalog(problem.m).items():
        for index, cfg in enumerate(configs):
            candidates[f"{family}:{index:02d}"] = {"family": family, "config": cfg}
    return candidates


def construct(problem, candidates, expected, repeats=1):
    functions, details = {}, {}
    for label, entry in candidates.items():
        fn = prepare_function(problem, entry["family"], entry["config"])
        try:
            metrics = check(problem, fn, expected, repeats=repeats)
            if not metrics["passed"]:
                raise RuntimeError(f"Incorrect {label}: {metrics}")
            resources = kernel_resources(fn)
        except Exception as exc:
            if type(exc).__name__ not in ("OutOfResources", "CompilationError"):
                raise
            details[label] = {**entry, "supported": False, "error": f"{type(exc).__name__}: {exc}"}
            continue
        functions[label] = fn
        details[label] = {**entry, "supported": True, "correctness": metrics, "resources": resources}
    return functions, details


def choose(details, timing):
    scores = {key: clocks["event"]["median_ms"] for key, clocks in timing["strategies"].items()}
    selected = {}
    for family in ("historical", "original_gemv_top1", "library_bmm", "historical_tuned",
                   "scheduled_dot", "fixed_dot", "independent_simt", "shared_simt"):
        available = [k for k in scores if details[k]["family"] == family]
        if available:
            best = min(available, key=scores.get)
            selected[family] = {**details[best], "tuning_label": best, "tuning_graph_event_ms": scores[best]}
    specialized = [key for key in selected if key in ("fixed_dot", "independent_simt", "shared_simt")]
    best_specialized = min(specialized, key=lambda k: selected[k]["tuning_graph_event_ms"])
    return selected, best_specialized


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("tune", "confirm", "smoke"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tuning", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.mode == "confirm" and not args.tuning:
        p.error("Confirmation requires frozen --tuning results")
    context.configure()
    record = context.ExperimentRecord(args.output, "occupancy_down_" + args.mode,
                                     {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    record.data.update(weight_seed=1, precision="BF16 input/output, FP32 accumulate; no reduced-precision library reductions",
                       scope="down-only, preallocated output; packing/classification/tile scheduling excluded",
                       tuning_seed=101, confirmation_seeds=[0, 11, 22],
                       criterion="5% improvement in every confirmation trial; graph event or both eager clocks; against fastest primary baseline within each trial")
    grid = workload_grid()
    frozen = {}
    if args.mode == "confirm":
        data = json.loads(args.tuning.read_text())
        if data["status"] != "complete" or data["arguments"]["limit"] is not None:
            p.error("Cannot confirm a partial/smoke tuning artifact")
        frozen = {(r["tokens_per_expert"], r["active_experts"]): r for r in data["rows"]}
        record.data["frozen_tuning_source_hashes"] = data["source_sha256_lf"]
    weights = weights_for()
    seeds = (0, 11, 22) if args.mode == "confirm" else (101,)
    with TelemetryLog(args.output.with_suffix(".telemetry.csv")):
        try:
            for seed in seeds:
                cases = grid.copy()
                random.Random(seed).shuffle(cases)
                if args.limit is not None:
                    cases = cases[:args.limit]
                if args.mode == "smoke":
                    cases = [(m, 8) for m in (1, 2, 4, 8, 16, 32, 64)]
                for m, active in cases:
                    problem = homogeneous(m, active, seed=seed, weights=weights)
                    expected = reference(problem)
                    candidates = (frozen[(m, active)]["selected"] if args.mode == "confirm" else attempts(problem))
                    if args.mode == "smoke":
                        candidates = {k: v for k, v in candidates.items() if ":" not in k or k.endswith(":00")}
                    functions, details = construct(problem, candidates, expected, repeats=3 if args.mode == "confirm" else 1)
                    row = {**problem.description(), "seed": seed, "attempts": details, "gpu_before": telemetry()}
                    if args.mode == "confirm":
                        row["best_specialized_family"] = frozen[(m, active)]["best_specialized_family"]
                        row["eager"] = paired_measure(functions, warmup=20, repetitions=100, seed=seed + m + active)
                    calls = 16 if active <= 8 else 4
                    row["graph"] = graph_measure(functions, calls=calls, warmup=10,
                                                  repetitions=60 if args.mode == "confirm" else 20,
                                                  seed=seed + m + active)
                    if args.mode != "confirm":
                        row["selected"], row["best_specialized_family"] = choose(details, row["graph"])
                    row["gpu_after"] = telemetry()
                    record.data["rows"].append(row)
                    record.save()
                    print(f"{args.mode} seed={seed} M={m} E={active} ({len(functions)} variants): complete", flush=True)
            record.finish()
        except Exception as exc:
            record.data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            record.save()
            raise


if __name__ == "__main__":
    main()
