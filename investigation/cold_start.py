"""First calls with an empty Triton disk cache; separate from steady-state timing."""

import bootstrap  # noqa: F401

# isort: split

import argparse
import os
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    args = p.parse_args()
    if args.cache_dir.exists() or args.output.exists():
        p.error("Use new cache and output paths")
    os.environ["TRITON_CACHE_DIR"] = str(args.cache_dir.resolve())
    import torch
    from phasemoe.config import MoEConfig
    from phasemoe.reference import ExpertWeights
    from phasemoe.triton_backend import moe_triton

    from common import Record, paired_measure, setup
    from workloads import make_route

    setup()
    record = Record(args.output, "fresh_triton_cache_first_calls", {"cache_dir": str(args.cache_dir)})
    c = MoEConfig()
    w = ExpertWeights.random(c, seed=1, device="cuda", dtype=torch.bfloat16)
    r = make_route(c, 8, "uniform").to("cuda")
    x = torch.randn(8, c.hidden_size, generator=torch.Generator().manual_seed(2)).cuda().bfloat16()
    with torch.inference_mode():
        for strategy in ("grouped", "hybrid", "fused"):
            torch.cuda.synchronize()
            t = time.perf_counter_ns()
            moe_triton(x, w, r, strategy=strategy)
            torch.cuda.synchronize()
            record.data["rows"].append({"strategy": strategy, "first_call_wall_ms": (time.perf_counter_ns() - t) / 1e6})
        from functools import partial
        record.data["steady_state"] = paired_measure({s: partial(moe_triton, x, w, r, strategy=s)
                                                       for s in ("grouped", "hybrid", "fused")})
    record.data["scope"] = "Empty Triton disk cache initially; CUDA context and weights initialized before timing. Later strategies reuse common gate/up compilation. Not process-start/model-load latency."
    record.finish()


if __name__ == "__main__":
    main()
