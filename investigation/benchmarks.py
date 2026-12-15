"""Randomized controlled comparisons; original kernels remain unchanged."""

import bootstrap  # noqa: F401

# isort: split

import argparse
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import torch
from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights
from phasemoe.routing import pack_routes
from phasemoe.triton_backend import KernelConfig, combine, moe_triton, prepare, project_down, project_gate_up

from common import Record, TelemetryLog, errors, independent_reference, paired_measure, setup, telemetry
from diagnostic_kernels import launch_combine, launch_down, launch_split
from workloads import describe, fingerprint, make_route, real_routes


def ablation_functions(x, weights, route, cfg):
    packed, ends = prepare(route, cfg)
    hidden = project_gate_up(x, weights, route, packed, ends, cfg)
    projected = project_down(hidden, weights, route, packed, ends, cfg, 0)
    out = torch.empty_like(x)

    def down(threshold=0):
        return launch_down(hidden, weights, route, packed, ends, cfg,
                           threshold=threshold, out=projected)[0]

    def gemv():
        return launch_split(hidden, weights, route, packed, cfg, out=projected)[0]

    def reduction(threshold=0, all_fused=False):
        return launch_combine(hidden, weights, projected, route, packed, cfg,
                              threshold=threshold, all_fused=all_fused, out=out)[0]

    def grouped():
        down()
        return reduction()

    def hybrid():
        down(1)
        return reduction(1)

    def separate():
        gemv()
        return reduction()

    functions = {"down_grouped": down, "down_gemv_unfused": gemv,
                 "down_combine_grouped": grouped, "down_combine_hybrid": hybrid,
                 "down_combine_fused": partial(reduction, 1, True),
                 "down_combine_gemv_separate": separate, "weighted_combine_only": reduction}
    # Identical hidden inputs, output dtype, packed rows, and rounding.
    expected_down = down().clone()
    check_down = errors(gemv(), expected_down)
    expected_output = grouped().clone()
    checks = {"gemv_vs_grouped_down": check_down}
    for name in ("down_combine_hybrid", "down_combine_fused", "down_combine_gemv_separate"):
        checks[name] = errors(functions[name](), expected_output)
    if not all(v["passed"] for v in checks.values()):
        raise RuntimeError(f"Ablation equivalence failed: {checks}")
    return functions, checks


def stage_functions(x, weights, route, cfg):
    packed, ends = prepare(route, cfg)
    hidden = project_gate_up(x, weights, route, packed, ends, cfg)
    projected_all = project_down(hidden, weights, route, packed, ends, cfg, 0)
    projected_heavy = project_down(hidden, weights, route, packed, ends, cfg, 1)
    fixed_output = combine(hidden, weights, projected_all, route, packed, cfg, 0)

    def ideal_precomputed_down_combine():
        # Diagnostic optimistic bound for these FIXED inputs only, never deployment.
        current_packed, current_ends = prepare(route, cfg)
        project_gate_up(x, weights, route, current_packed, current_ends, cfg)
        return fixed_output

    functions = {
        "metadata_pack_and_tiles": partial(prepare, route, cfg),
        "metadata_pack_only": partial(pack_routes, route),
        "metadata_tile_ends_only": lambda: ((packed.counts + cfg.block_m - 1) // cfg.block_m).cumsum(0),
        "gate_up_activation": partial(project_gate_up, x, weights, route, packed, ends, cfg),
        "down_grouped": partial(project_down, hidden, weights, route, packed, ends, cfg, 0),
        "down_heavy": partial(project_down, hidden, weights, route, packed, ends, cfg, 1),
        "combine_grouped": partial(combine, hidden, weights, projected_all, route, packed, cfg, 0),
        "combine_hybrid": partial(combine, hidden, weights, projected_heavy, route, packed, cfg, 1),
        "combine_fused": partial(combine, hidden, weights, hidden, route, packed, cfg, 1, True),
        "classification_only_diagnostic": lambda: (packed.counts > 0) & (packed.counts <= 1),
        "ideal_precomputed_down_combine": ideal_precomputed_down_combine,
    }
    for strategy in ("grouped", "hybrid", "fused"):
        functions["full_" + strategy] = partial(moe_triton, x, weights, route, strategy=strategy, config=cfg)
        functions["prepared_" + strategy] = partial(moe_triton, x, weights, route, strategy=strategy,
                                                    config=cfg, prepared=(packed, ends))
    return functions


def sensitivity_functions(x, weights, route, cfg):
    packed, ends = prepare(route, cfg)
    hidden = project_gate_up(x, weights, route, packed, ends, cfg)
    projected = project_down(hidden, weights, route, packed, ends, cfg, 0)
    out = torch.empty_like(x)
    variants = {
        "original": (cfg, None),
        "combine_n16": (replace(cfg, combine_n=16), None),
        "combine_n64": (replace(cfg, combine_n=64), None),
        "combine_k64": (replace(cfg, combine_k=64), None),
        "combine_k256": (replace(cfg, combine_k=256), None),
        "warps8": (replace(cfg, num_warps=8), None),
        "stages1": (cfg, 1), "stages2": (cfg, 2),
    }
    functions, configs = {}, {}
    expected = combine(hidden, weights, projected, route, packed, cfg, 0)
    for name, (variant, stages) in variants.items():
        fn = partial(launch_combine, hidden, weights, projected, route, packed, variant,
                     threshold=1, all_fused=False, out=out, stages=stages)
        check = errors(fn()[0], expected)
        if not check["passed"]:
            raise RuntimeError(f"Sensitivity variant failed: {name}: {check}")
        functions[name] = fn
        configs[name] = {"config": asdict(variant), "num_stages_override": stages, "check": check}
    return functions, configs


def workload_cases(mode, config, seed):
    if mode == "full":
        for tokens in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
            for kind in ("uniform", "balanced", "skewed", "longtail"):
                yield kind, make_route(config, tokens, kind, seed), {"source": "synthetic stress test"}
        for tokens in (8, 32):
            for q in (0, 8, 16, 32, 48, 56):
                yield f"mix_{q}", make_route(config, tokens, f"mix_{q}", seed), {
                    "source": "synthetic fixed-assignment control", "replaced_assignments": q}
        for name, route, provenance in real_routes():
            yield name, route, provenance
    else:
        cases = [(1, "uniform"), (8, "balanced"), (8, "uniform"), (8, "mix_32"),
                 (32, "uniform"), (128, "balanced"), (512, "uniform"), (512, "balanced")]
        if mode == "sensitivity":
            cases = [(8, "balanced"), (8, "mix_32"), (32, "uniform")]
        for tokens, kind in cases:
            yield kind, make_route(config, tokens, kind, seed), {"source": "synthetic stress test"}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["full", "stages", "ablations", "sensitivity"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 11, 22])
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repetitions", type=int, default=100)
    p.add_argument("--limit", type=int, help="smoke only; record remains explicitly limited")
    args = p.parse_args()
    if args.repetitions < 2 or args.warmup < 1:
        p.error("Use positive warmup and at least two samples")
    setup()
    record = Record(args.output, "controlled_" + args.mode, vars(args) | {"output": str(args.output)})
    config, cfg = MoEConfig(), KernelConfig()
    record.data.update(config=asdict(config), kernel_config=asdict(cfg), weight_seed=1,
                       scope="expert block or named isolated stage; router/attention/norm excluded",
                       resident_tensors=True, independent_trials="route/input/order seeds; same weights",
                       timing_note="Isolated medians are not additive. Profiler is disabled.")
    weights = ExpertWeights.random(config, seed=1, dtype=torch.bfloat16, device="cuda")
    with TelemetryLog(args.output.with_suffix(".telemetry.csv")):
        try:
            for seed in args.seeds:
                for idx, (name, route_cpu, provenance) in enumerate(workload_cases(args.mode, config, seed)):
                    if args.limit is not None and idx >= args.limit:
                        break
                    route = route_cpu.to("cuda")
                    x = torch.randn(route.num_tokens, config.hidden_size,
                                    generator=torch.Generator().manual_seed(seed + 2)).cuda().bfloat16()
                    reference = independent_reference(x, weights, route)
                    checks = {s: errors(moe_triton(x, weights, route, strategy=s), reference)
                              for s in ("grouped", "hybrid", "fused")}
                    if not all(v["passed"] for v in checks.values()):
                        raise RuntimeError(f"Correctness failed before timing {name}: {checks}")
                    details = {}
                    if args.mode == "full":
                        functions = {s: partial(moe_triton, x, weights, route, strategy=s)
                                     for s in ("grouped", "hybrid", "fused")}
                    elif args.mode == "stages":
                        functions = stage_functions(x, weights, route, cfg)
                        details["classification_note"] = "Standalone mask is diagnostic; original classifier is inline in compute kernels"
                    elif args.mode == "ablations":
                        functions, details = ablation_functions(x, weights, route, cfg)
                        details["allocation_policy"] = "All isolated down/combine outputs preallocated identically"
                    else:
                        functions, details = sensitivity_functions(x, weights, route, cfg)
                    row = {"workload": name, "tokens": route.num_tokens, "seed": seed,
                           "route_sha256": fingerprint(route_cpu), "occupancy": describe(route_cpu),
                           "provenance": provenance, "correctness": checks, "details": details,
                           "gpu_before": telemetry()}
                    row["timing"] = paired_measure(functions, warmup=args.warmup,
                                                   repetitions=args.repetitions, seed=seed + idx)
                    row["gpu_after"] = telemetry()
                    record.data["rows"].append(row)
                    record.save()
                    print(f"{args.mode} seed={seed} T={route.num_tokens} {name}: complete", flush=True)
            record.finish()
        except Exception as exc:
            record.data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            record.save()
            raise


if __name__ == "__main__":
    main()
