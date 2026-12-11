"""Experimental down-only kernels: prepared grouped dot and compile-time-M variants."""

import context  # noqa: F401

# isort: split

from functools import partial

import torch
import triton
import triton.language as tl
from diagnostic_kernels import _split_gemv
from phasemoe.triton_backend import _down


@triton.jit
def _scheduled_dot(X, W, Z, Schedule, I: tl.constexpr, H: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    expert = tl.load(Schedule + tile * 3)
    start = tl.load(Schedule + tile * 3 + 1)
    stop = tl.load(Schedule + tile * 3 + 2)
    rows = start + tl.arange(0, BM)
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in range(tl.cdiv(I, BK)):
        kk = k * BK + ks
        a = tl.load(X + rows[:, None] * I + kk[None, :], (rows[:, None] < stop) & (kk[None, :] < I), 0)
        b = tl.load(W + expert * I * H + kk[:, None] * H + ns[None, :],
                    (kk[:, None] < I) & (ns[None, :] < H), 0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(Z + rows[:, None] * H + ns[None, :], acc, (rows[:, None] < stop) & (ns[None, :] < H))


@triton.jit
def _fixed_dot(X, W, Z, ExpertIds, Offsets, I: tl.constexpr, H: tl.constexpr, M: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    expert = tl.load(ExpertIds + tl.program_id(0))
    base = tl.load(Offsets + expert)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    ns = tl.program_id(2) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in range(tl.cdiv(I, BK)):
        kk = k * BK + ks
        a = tl.load(X + (base + rows[:, None]) * I + kk[None, :], (rows[:, None] < M) & (kk[None, :] < I), 0)
        b = tl.load(W + expert * I * H + kk[:, None] * H + ns[None, :],
                    (kk[:, None] < I) & (ns[None, :] < H), 0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(Z + (base + rows[:, None]) * H + ns[None, :], acc, (rows[:, None] < M) & (ns[None, :] < H))


@triton.jit
def _fixed_simt(X, W, Z, ExpertIds, Offsets, I: tl.constexpr, H: tl.constexpr, M: tl.constexpr,
                RM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    expert = tl.load(ExpertIds + tl.program_id(0))
    base = tl.load(Offsets + expert)
    rows = tl.program_id(1) * RM + tl.arange(0, RM)
    ns = tl.program_id(2) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((RM, BN), 0, tl.float32)
    for k in range(tl.cdiv(I, BK)):
        kk = k * BK + ks
        # One weight tile serves every row in this program. No cross-expert sharing.
        b = tl.load(W + expert * I * H + kk[:, None] * H + ns[None, :],
                    (kk[:, None] < I) & (ns[None, :] < H), 0).to(tl.float32)
        a = tl.load(X + (base + rows[:, None]) * I + kk[None, :],
                    (rows[:, None] < M) & (kk[None, :] < I), 0).to(tl.float32)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
    tl.store(Z + (base + rows[:, None]) * H + ns[None, :], acc, (rows[:, None] < M) & (ns[None, :] < H))


def dot_catalog():
    # Identical bounded budgets for historical, scheduled, and fixed-M dot.
    return [{"bm": bm, "bn": bn, "bk": bk, "warps": warps, "stages": stages}
            for bm, bn, bk, warps, stages in [
                (16, 32, 32, 4, 3), (16, 64, 32, 4, 3), (16, 64, 64, 4, 3),
                (16, 128, 32, 4, 3), (16, 128, 64, 4, 3), (16, 128, 64, 4, 2),
                (16, 256, 32, 4, 3), (16, 128, 64, 8, 3),
                (32, 64, 32, 4, 3), (32, 64, 64, 4, 3),
                (32, 128, 32, 4, 3), (32, 128, 64, 8, 3)]]


def simt_catalog(m, shared):
    row_sizes = [1] if not shared else sorted({min(m, 2), min(m, 4), min(m, 8)})
    if shared:
        # Four tiles per row-group size, at most twelve candidates.
        configs = [(r, n, k, 4) for r in row_sizes for n, k in ((32, 32), (64, 32), (32, 64), (64, 64))]
    else:
        configs = [(1, n, k, w) for n, k, w in
                   ((16, 128, 4), (32, 64, 4), (32, 128, 4), (32, 256, 4),
                    (64, 64, 4), (64, 128, 4), (64, 256, 4), (128, 64, 4),
                    (128, 128, 4), (32, 128, 8), (64, 128, 8), (128, 128, 8))]
    return [{"rm": r, "bn": n, "bk": k, "warps": w, "stages": 3} for r, n, k, w in configs]


def catalog(m):
    result = {family: dot_catalog() for family in ("historical_tuned", "scheduled_dot", "fixed_dot")}
    result["independent_simt"] = simt_catalog(m, False)
    if m > 1:
        result["shared_simt"] = simt_catalog(m, True)
    return result


HISTORICAL_CONFIG = {"bm": 16, "bn": 64, "bk": 32, "warps": 4, "stages": 3}


def prepare_function(problem, family, cfg=None, *, expert_ids=None, m=None, schedule=None):
    """All shape/view/metadata preparation occurs here, never inside isolated timing."""
    x, w, z = problem.hidden, problem.weights, problem.out
    ids = problem.expert_ids if expert_ids is None else expert_ids
    m = problem.m if m is None else m
    if family == "library_bmm":
        if problem.active_start is None or problem.m is None:
            raise ValueError("bmm control requires a homogeneous contiguous expert range")
        a = x.view(problem.active, problem.m, problem.i)
        b = w[problem.active_start:problem.active_start + problem.active]
        out = z.view(problem.active, problem.m, problem.h)
        return partial(torch.bmm, a, b, out=out)
    if family == "original_gemv_top1":
        # Historical GEMV arithmetic, adapted to independent down assignments.
        per_row_ids = torch.repeat_interleave(torch.arange(64, device=x.device),
                                             torch.tensor(problem.counts_cpu, device=x.device))
        inverse = torch.arange(len(x), device=x.device)
        counts = torch.tensor(problem.counts_cpu, device=x.device)
        return partial(_split_gemv[(len(x), triton.cdiv(problem.h, 32))],
                       x, w, z, per_row_ids, inverse, counts, problem.h, problem.i, 1, 1, True,
                       32, 128, num_warps=4, num_stages=3)
    options = {"num_warps": cfg["warps"], "num_stages": cfg["stages"]}
    if family in ("historical", "historical_tuned"):
        ends = problem.tile_ends(cfg["bm"])
        grid = (triton.cdiv(len(x), cfg["bm"]) + 63, triton.cdiv(problem.h, cfg["bn"]))
        return partial(_down[grid], x, w, problem.offsets, ends, z, problem.h, problem.i,
                       64, 64, 0, cfg["bm"], cfg["bn"], cfg["bk"], **options)
    if family == "scheduled_dot":
        tiles = problem.schedule(cfg["bm"]) if schedule is None else schedule
        grid = (len(tiles), triton.cdiv(problem.h, cfg["bn"]))
        return partial(_scheduled_dot[grid], x, w, z, tiles, problem.i, problem.h,
                       cfg["bm"], cfg["bn"], cfg["bk"], **options)
    if family == "fixed_dot":
        grid = (len(ids), triton.cdiv(m, cfg["bm"]), triton.cdiv(problem.h, cfg["bn"]))
        return partial(_fixed_dot[grid], x, w, z, ids, problem.offsets, problem.i, problem.h, m,
                       cfg["bm"], cfg["bn"], cfg["bk"], **options)
    if family in ("independent_simt", "shared_simt"):
        grid = (len(ids), triton.cdiv(m, cfg["rm"]), triton.cdiv(problem.h, cfg["bn"]))
        return partial(_fixed_simt[grid], x, w, z, ids, problem.offsets, problem.i, problem.h, m,
                       cfg["rm"], cfg["bn"], cfg["bk"], **options)
    raise ValueError(f"Unknown family {family}")
