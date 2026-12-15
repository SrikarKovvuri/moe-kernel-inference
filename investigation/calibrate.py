"""Empirical hardware reference rates and a synthetic router-inclusive control."""

import bootstrap  # noqa: F401

# isort: split

import argparse
from functools import partial
from pathlib import Path

import torch
import triton
import triton.language as tl
from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights
from phasemoe.routing import Routing
from phasemoe.triton_backend import moe_triton

from common import Record, TelemetryLog, errors, independent_reference, paired_measure, setup


@triton.jit
def _one_store(Out):
    tl.store(Out, 0.0)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    setup()
    record = Record(args.output, "empirical_reference_rates_and_synthetic_router", {})
    with TelemetryLog(args.output.with_suffix(".telemetry.csv")):
        a = torch.randn(4096, 4096, device="cuda")
        b = torch.randn_like(a)
        out = torch.empty_like(a)
        ah, bh, oh = a.bfloat16(), b.bfloat16(), out.bfloat16()
        source = torch.empty(64 * 1024 * 1024, device="cuda", dtype=torch.float32).fill_(1)
        target = torch.empty_like(source)
        one = torch.empty(1, device="cuda")
        functions = {"copy_256_MiB": partial(target.copy_, source),
                     "dense_fp32_gemm_4096": partial(torch.mm, a, b, out=out),
                     "dense_bf16_gemm_4096": partial(torch.mm, ah, bh, out=oh),
                     "one_store_launch": lambda: _one_store[(1,)](one), "empty_event_pair": lambda: None}
        record.data["calibration"] = paired_measure(functions)
        record.data["calibration_definitions"] = {
            "copy_logical_bytes": 2 * source.numel() * source.element_size(),
            "gemm_useful_flops": 2 * 4096**3,
            "meaning": "Measured reference rates, not theoretical peaks or hardware DRAM counters. Copy working set exceeds L2. GEMMs use resident inputs.",
        }
        del functions, a, b, out, ah, bh, oh, source, target
        config = MoEConfig()
        weights = ExpertWeights.random(config, seed=1, device="cuda", dtype=torch.bfloat16)
        router = (torch.randn(64, 2048, generator=torch.Generator().manual_seed(91)) / 2048**.5).cuda().bfloat16()
        for tokens in (1, 8, 128, 512):
            x = torch.randn(tokens, 2048, generator=torch.Generator().manual_seed(2)).cuda().bfloat16()

            def route_fn():
                logits = torch.nn.functional.linear(x, router)
                probabilities = logits.float().softmax(-1)
                values, ids = probabilities.topk(8, dim=-1)
                return Routing(ids, values, 64)

            route = route_fn()
            expected = independent_reference(x, weights, route)

            def layer(strategy):
                return moe_triton(x, weights, route_fn(), strategy=strategy)

            functions = {"router_only": route_fn}
            checks = {}
            for strategy in ("grouped", "hybrid", "fused"):
                functions["router_inclusive_" + strategy] = partial(layer, strategy)
                checks[strategy] = errors(layer(strategy), expected)
                if not checks[strategy]["passed"]:
                    raise RuntimeError("Router-inclusive control failed")
            row = {"tokens": tokens, "correctness": checks,
                   "scope": "synthetic random router linear + FP32 softmax/top8 + expert block; no attention/norm; not checkpoint parity",
                   "timing": paired_measure(functions)}
            record.data["rows"].append(row)
            record.save()
        record.finish()


if __name__ == "__main__":
    main()
