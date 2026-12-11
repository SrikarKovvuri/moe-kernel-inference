"""Investigate the scaled-input failure without changing tolerance or kernels."""

import bootstrap  # noqa: F401

# isort: split

import argparse
from pathlib import Path

import torch
from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights, moe_torch
from phasemoe.triton_backend import moe_triton

from common import Record, errors, independent_reference, setup
from workloads import make_route


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    setup()
    record = Record(args.output, "numerical_failure_investigation", {})
    c = MoEConfig()
    r = make_route(c, 8, "uniform", 11).to("cuda")
    w = ExpertWeights.random(c, seed=1, dtype=torch.bfloat16, device="cuda")
    x = (4 * torch.randn(8, c.hidden_size, generator=torch.Generator().manual_seed(13))).cuda().bfloat16()
    fp32 = independent_reference(x, w, r)
    fp64 = independent_reference(x, w, r, double=True)
    rounded = independent_reference(x, w, r, rounded=True)
    grouped = moe_triton(x, w, r, strategy="grouped")
    historical_torch = moe_torch(x, w, r)
    bad = (grouped.float() - fp32).abs() > .02 + .03 * fp32.abs()
    record.data["fp32_reference_vs_fp64"] = errors(fp32, fp64, atol=1e-4, rtol=1e-4)
    record.data["rounded_vs_unrounded"] = errors(rounded, fp64)
    record.data["historical_pytorch_vs_fp64"] = errors(historical_torch, fp64)
    record.data["failed_elements"] = [{"token": int(t), "column": int(col),
                                        "grouped": float(grouped[t, col]), "fp32": float(fp32[t, col]),
                                        "fp64": float(fp64[t, col]), "rounded_reference": float(rounded[t, col]),
                                        "historical_pytorch": float(historical_torch[t, col]),
                                        "allowed_error": float(.02 + .03 * fp32[t, col].abs())}
                                       for t, col in bad.nonzero().cpu().tolist()]
    for strategy in ("grouped", "hybrid", "fused"):
        actual = moe_triton(x, w, r, strategy=strategy)
        record.data["rows"].append({"strategy": strategy, "vs_grouped": errors(actual, grouped),
                                     "vs_rounded": errors(actual, rounded), "vs_fp64": errors(actual, fp64)})
    # Caller-autocast limitation in the original PyTorch implementation (not GPU kernel math).
    tiny = MoEConfig.tiny()
    tr = make_route(tiny, 8, "uniform")
    tw = ExpertWeights.random(tiny, seed=1)
    tx = torch.randn(8, tiny.hidden_size, generator=torch.Generator().manual_seed(2))
    normal = moe_torch(tx, tw, tr)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ambient = moe_torch(tx, tw, tr)
    record.data["historical_reference_ambient_cpu_autocast"] = errors(ambient, normal, atol=1e-6, rtol=1e-5)
    record.data["interpretation"] = (
        "Original absolute/relative tolerance is kept unchanged. Scaled-input mathematical parity "
        "is not claimed. Inspect FP64, rounded contract and grouped comparison to separate "
        "storage-rounding effects from selective-kernel indexing or accumulation errors."
    )
    record.finish()
    print(record.data["failed_elements"], flush=True)


if __name__ == "__main__":
    main()
