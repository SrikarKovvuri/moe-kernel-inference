"""Independent numerical audit of unmodified kernels and diagnostic split."""

import bootstrap  # noqa: F401

# isort: split


import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights
from phasemoe.triton_backend import KernelConfig, moe_triton, prepare, project_gate_up

from common import Record, errors, independent_reference, setup
from diagnostic_kernels import launch_combine, launch_down, launch_split
from workloads import describe, fingerprint, make_route, real_routes


def check_case(weights, config, route_cpu, name, seed, scale=1.0):
    route = route_cpu.to("cuda")
    x = (torch.randn(route.num_tokens, config.hidden_size,
                     generator=torch.Generator().manual_seed(seed + 2)) * scale).to(
                         device="cuda", dtype=weights.gate.dtype)
    ref = independent_reference(x, weights, route)
    rounded = independent_reference(x, weights, route, rounded=True)
    cfg = KernelConfig()
    results = {}
    for strategy in ("grouped", "hybrid", "fused"):
        for threshold in ([0, 1, 2, 4] if strategy == "hybrid" else [1]):
            key = f"{strategy}_threshold{threshold}"
            actual = moe_triton(x, weights, route, strategy=strategy, threshold=threshold)
            fp32 = errors(actual, ref)
            same_rounding = errors(actual, rounded)
            repeats = [moe_triton(x, weights, route, strategy=strategy, threshold=threshold)
                       for _ in range(3)]
            results[key] = {"fp32_math": fp32, "rounded_contract": same_rounding,
                            "repeated_bitwise_equal": all(torch.equal(actual, v) for v in repeats),
                            "repeated_max_abs": max(float((actual.float() - v.float()).abs().max())
                                                    if actual.numel() else 0.0 for v in repeats)}
    poison = None
    if route.num_tokens:
        packed, ends = prepare(route, cfg)
        hidden = project_gate_up(x, weights, route, packed, ends, cfg)
        projected = torch.full((route.num_tokens * route.top_k, config.hidden_size), float("nan"),
                               device="cuda", dtype=x.dtype)
        projected, _ = launch_down(hidden, weights, route, packed, ends, cfg, threshold=1, out=projected)
        row_experts = route.expert_ids.flatten()[packed.assignment_ids]
        light = packed.counts[row_experts] <= 1
        poison = {"light_rows": int(light.sum()),
                  "light_rows_remain_nan": bool(torch.isnan(projected[light]).all()),
                  "heavy_rows_finite": bool(torch.isfinite(projected[~light]).all())}
        combined, _ = launch_combine(hidden, weights, projected, route, packed, cfg, threshold=1)
        poison["combined_correct"] = errors(combined, ref)
        split, _ = launch_split(hidden, weights, route, packed, cfg)
        separated, _ = launch_combine(hidden, weights, split, route, packed, cfg)
        results["diagnostic_gemv_then_combine"] = {"fp32_math": errors(separated, ref),
                                                   "rounded_contract": errors(separated, rounded)}
    return {"workload": name, "seed": seed, "input_scale": scale, "config": asdict(config),
            "dtype": str(weights.gate.dtype), "route_sha256": fingerprint(route_cpu),
            "occupancy": describe(route_cpu), "strategies": results, "poison_test": poison}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tiny", action="store_true")
    args = p.parse_args()
    setup()
    record = Record(args.output, "independent_correctness", {"tiny": args.tiny})
    config = MoEConfig(37, 53, 64, 8) if args.tiny else MoEConfig()
    workloads = [(t, kind) for t in (0, 1, 2, 4, 8, 16, 32, 128, 512)
                 for kind in ("uniform", "balanced", "skewed", "longtail")]
    workloads += [(8, f"mix_{n}") for n in (0, 8, 16, 32, 48, 56)]
    workloads += [(32, f"active_{n}") for n in (8, 16, 32, 64)]
    weights = ExpertWeights.random(config, seed=1, dtype=torch.bfloat16, device="cuda")
    try:
        for tokens, kind in workloads:
            row = check_case(weights, config, make_route(config, tokens, kind), kind, 0)
            record.data["rows"].append(row)
            record.save()
            if not all(v["fp32_math"]["passed"] and v["rounded_contract"]["passed"]
                       for v in row["strategies"].values()):
                raise RuntimeError(f"Numerical failure: {kind} T={tokens}")
            if row["poison_test"] and not (row["poison_test"]["light_rows_remain_nan"] and
                                           row["poison_test"]["heavy_rows_finite"] and
                                           row["poison_test"]["combined_correct"]["passed"]):
                raise RuntimeError("Poison test failed")
            print(f"correctness {kind} T={tokens}: passed", flush=True)
        for name, route, provenance in real_routes():
            row = check_case(weights, config, route, name, 0)
            row["trace_provenance"] = provenance
            row["weight_source"] = "random; real routes only, not a pretrained quality test"
            record.data["rows"].append(row)
            record.save()
            if not all(v["fp32_math"]["passed"] for v in row["strategies"].values()):
                raise RuntimeError(f"Real-route replay numerical failure: {name}")
        for scale in (.25, 4.0):
            row = check_case(weights, config, make_route(config, 8, "uniform", 11),
                             "scaled_input", 11, scale)
            record.data["rows"].append(row)
            record.save()
            if not all(v["fp32_math"]["passed"] for v in row["strategies"].values()):
                raise RuntimeError(f"Scaled numerical failure: {scale}")
        record.finish()
    except Exception as exc:
        record.data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        record.save()
        raise
    print(json.dumps({"cases": len(record.data["rows"]), "status": record.data["status"]}))


if __name__ == "__main__":
    main()
