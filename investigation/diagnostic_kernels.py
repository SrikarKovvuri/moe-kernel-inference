"""Diagnostic-only split of the original combine kernel, plus launch instrumentation.

No production imports this module. _split_gemv preserves the original token/tile
ownership, serial slot loop, K loop, arithmetic and rounding. Only the epilogue
changes: store each expert's projected row, then run the original grouped combine.
This is an ablation, not a proposed optimization.
"""

import bootstrap  # noqa: F401

# isort: split


import torch
import triton
import triton.language as tl
from phasemoe import triton_backend as original


@triton.jit
def _split_gemv(Hidden, Down, Projected, Ids, Inverse, Counts,
                H: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr,
                THRESHOLD: tl.constexpr, ALL_FUSED: tl.constexpr,
                BN: tl.constexpr, BK: tl.constexpr):
    token = tl.program_id(0)
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    for slot in range(TOP_K):
        assignment = token * TOP_K + slot
        row = tl.load(Inverse + assignment)
        expert = tl.load(Ids + assignment)
        count = tl.load(Counts + expert)
        if ALL_FUSED or count <= THRESHOLD:
            value = tl.full((BN,), 0, tl.float32)
            for block in range(tl.cdiv(I, BK)):
                kk = block * BK + ks
                av = tl.load(Hidden + row * I + kk, kk < I, other=0).to(tl.float32)
                bv = tl.load(Down + expert * I * H + kk[:, None] * H + ns[None, :],
                             (kk[:, None] < I) & (ns[None, :] < H), other=0).to(tl.float32)
                value += tl.sum(av[:, None] * bv, axis=0)
            tl.store(Projected + row * H + ns, value.to(Projected.dtype.element_ty), ns < H)


def launch_down(hidden, weights, route, packed, ends, cfg, *, threshold=0, out=None, stages=None):
    e, i, h = weights.down.shape
    if out is None:
        out = torch.empty((hidden.shape[0], h), device=hidden.device, dtype=hidden.dtype)
    options = {"num_warps": cfg.num_warps}
    if stages is not None:
        options["num_stages"] = stages
    capacity = triton.cdiv(hidden.shape[0], cfg.block_m) + e - 1
    compiled = original._down[(capacity, triton.cdiv(h, cfg.block_n))](
        hidden, weights.down, packed.offsets, ends, out, h, i, e, triton.next_power_of_2(e),
        threshold, cfg.block_m, cfg.block_n, cfg.block_k, **options)
    return out, compiled


def launch_combine(hidden, weights, projected, route, packed, cfg, *, threshold=0,
                   all_fused=False, out=None, stages=None):
    _, i, h = weights.down.shape
    if out is None:
        out = torch.empty((route.num_tokens, h), device=hidden.device, dtype=hidden.dtype)
    options = {"num_warps": cfg.num_warps}
    if stages is not None:
        options["num_stages"] = stages
    compiled = original._combine[(route.num_tokens, triton.cdiv(h, cfg.combine_n))](
        hidden, weights.down, projected, route.expert_ids, route.weights, packed.inverse,
        packed.counts, out, h, i, route.top_k, threshold, all_fused,
        cfg.combine_n, cfg.combine_k, **options)
    return out, compiled


def launch_split(hidden, weights, route, packed, cfg, *, threshold=1, all_fused=True, out=None):
    _, i, h = weights.down.shape
    if out is None:
        out = torch.empty((hidden.shape[0], h), device=hidden.device, dtype=hidden.dtype)
    compiled = _split_gemv[(route.num_tokens, triton.cdiv(h, cfg.combine_n))](
        hidden, weights.down, out, route.expert_ids, packed.inverse, packed.counts,
        h, i, route.top_k, threshold, all_fused, cfg.combine_n, cfg.combine_k,
        num_warps=cfg.num_warps)
    return out, compiled


def instrumented_full(x, weights, route, cfg, strategy, *, annotations=False):
    """Original operations with named profiler ranges, not used for ordinary timing."""
    from contextlib import nullcontext

    def scope(name):
        return torch.profiler.record_function(name) if annotations else nullcontext()

    with scope("metadata_pack_and_tiles"):
        packed, ends = original.prepare(route, cfg)
    with scope("gate_up_activation"):
        hidden = original.project_gate_up(x, weights, route, packed, ends, cfg)
    threshold = 0 if strategy == "grouped" else 1
    if strategy == "fused":
        projected = hidden
    else:
        with scope("down_grouped" if strategy == "grouped" else "down_heavy"):
            projected = original.project_down(hidden, weights, route, packed, ends, cfg, threshold)
    with scope("weighted_combine" if strategy == "grouped" else "direct_down_and_combine"):
        return original.combine(hidden, weights, projected, route, packed, cfg, threshold,
                                all_fused=strategy == "fused")
