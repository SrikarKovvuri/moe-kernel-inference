"""Probe actual locally installed backend contracts; do not install dependencies."""

import context

# isort: split

import argparse
import importlib.util
from pathlib import Path

import torch
from common import errors


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    context.configure()
    record = context.ExperimentRecord(args.output, "local_backend_probe", {})
    record.data["packages"] = {n: bool(importlib.util.find_spec(n)) for n in
                               ("grouped_gemm", "megablocks", "flashinfer", "cutlass", "transformer_engine")}
    record.data["grouped_mm_overloads"] = torch.ops.aten._grouped_mm.overloads()
    x = torch.randn(8, 2, 1024, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(8, 1024, 2048, device="cuda") / 32).bfloat16()
    out = torch.empty(8, 2, 2048, device="cuda", dtype=torch.bfloat16)
    expected = torch.stack([torch.nn.functional.linear(a.float(), b.float().T) for a, b in zip(x, w)])
    torch.bmm(x, w, out=out)
    record.data["bmm"] = {"available": True, "preallocated_output": True,
                          "check": errors(out, expected, atol=.005, rtol=.005),
                          "scope": "mature strided batched GEMM for equal-size groups, not jagged grouped GEMM",
                          "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}
    for label, fn in {
        "3d_batched": lambda: torch._grouped_mm(x, w),
        "2d_packed": lambda: torch._grouped_mm(x.flatten(0, 1), w, offs=torch.arange(2, 17, 2, device="cuda", dtype=torch.int32)),
        "preallocated": lambda: torch._grouped_mm(x, w, out=out),
    }.items():
        try:
            result = fn()
            torch.cuda.synchronize()
            outcome = {"supported": True, "shape": list(result.shape), "dtype": str(result.dtype)}
        except Exception as exc:
            outcome = {"supported": False, "error": f"{type(exc).__name__}: {exc}"}
        record.data["rows"].append({"probe": label, **outcome})
        record.save()
        print(label, outcome, flush=True)
    record.finish()


if __name__ == "__main__":
    main()
