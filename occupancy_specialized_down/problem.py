"""Packed down-only problems; expert occupancy is independent of inference tokens."""

import context  # noqa: F401

# isort: split

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from common import errors


def workload_grid():
    pairs = {(m, e) for m in (1, 2, 4, 8, 16, 32, 64) for e in (1, 8, 32, 64)}
    pairs.update((m, 64 // m) for m in (1, 2, 4, 8, 16))
    return sorted(pairs)


@dataclass
class Problem:
    hidden: torch.Tensor
    weights: torch.Tensor
    counts_cpu: list
    offsets: torch.Tensor
    expert_ids: torch.Tensor
    storage: torch.Tensor
    m: int | None
    active_start: int | None

    @property
    def out(self):
        return self.storage[1:-1]

    @property
    def active(self):
        return len(self.expert_ids)

    @property
    def assignments(self):
        return len(self.hidden)

    @property
    def i(self):
        return self.weights.shape[1]

    @property
    def h(self):
        return self.weights.shape[2]

    def description(self):
        return {"tokens_per_expert": self.m, "active_experts": self.active,
                "assignments": self.assignments, "counts": self.counts_cpu,
                "active_start": self.active_start, "expert_launch_order": self.expert_ids.cpu().tolist(),
                "distinct_down_weight_bytes": self.active * self.i * self.h * 2,
                "resident_weight_pool_bytes": self.weights.numel() * self.weights.element_size(),
                "useful_down_flops": 2 * self.assignments * self.i * self.h,
                "I": self.i, "H": self.h, "dtype": str(self.hidden.dtype),
                "scope": "synthetic down-projection microbenchmark; M is tokens assigned per expert"}

    def schedule(self, block_m, experts=None):
        offsets = [0]
        for count in self.counts_cpu:
            offsets.append(offsets[-1] + count)
        chosen = range(len(self.counts_cpu)) if experts is None else experts
        rows = [(e, offsets[e] + start, offsets[e + 1]) for e in chosen
                for start in range(0, self.counts_cpu[e], block_m)]
        return torch.tensor(rows, dtype=torch.int32, device=self.hidden.device).reshape(-1, 3)

    def tile_ends(self, block_m):
        counts = torch.tensor(self.counts_cpu, dtype=torch.int64, device=self.hidden.device)
        return ((counts + block_m - 1) // block_m).cumsum(0)


def weights_for(seed=1, i=1024, h=2048, device="cuda"):
    return (torch.randn(64, i, h, generator=torch.Generator().manual_seed(seed)) / i**.5).to(
        device=device, dtype=torch.bfloat16)


def homogeneous(m, active, *, seed, weights, scale=1):
    if m < 1 or not 1 <= active <= 64:
        raise ValueError("Positive M and 1..64 experts required")
    gen = torch.Generator().manual_seed(seed)
    start = int(torch.randint(0, 65 - active, (1,), generator=gen))
    counts = [m if start <= e < start + active else 0 for e in range(64)]
    ids = (torch.randperm(active, generator=gen) + start).to(weights.device)
    return from_counts(counts, seed=seed, weights=weights, scale=scale,
                       m=m, active_start=start, expert_ids=ids)


def from_counts(counts, *, seed, weights, scale=1, m=None, active_start=None, expert_ids=None):
    if len(counts) != len(weights) or any(c < 0 for c in counts):
        raise ValueError("Nonnegative count required for each expert")
    gen = torch.Generator().manual_seed(seed + 700)
    hidden = (torch.randn(sum(counts), weights.shape[1], generator=gen) * scale).to(
        device=weights.device, dtype=torch.bfloat16)
    offsets = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], device=weights.device)
    if expert_ids is None:
        expert_ids = torch.tensor([e for e, n in enumerate(counts) if n], device=weights.device)
    storage = torch.full((len(hidden) + 2, weights.shape[2]), float("nan"), device=weights.device, dtype=hidden.dtype)
    return Problem(hidden, weights, counts, offsets, expert_ids, storage, m, active_start)


@torch.inference_mode()
def reference(problem, *, double=False):
    dtype = torch.float64 if double else torch.float32
    expected = torch.empty(problem.assignments, problem.h, dtype=dtype, device=problem.hidden.device)
    start = 0
    with torch.autocast(problem.hidden.device.type, enabled=False):
        for e, count in enumerate(problem.counts_cpu):
            if count:
                expected[start:start + count] = F.linear(problem.hidden[start:start + count].to(dtype),
                                                       problem.weights[e].to(dtype).T)
            start += count
    return expected


@torch.inference_mode()
def check(problem, fn, expected, *, repeats=1):
    problem.storage.fill_(float("nan"))
    fn()
    metrics = errors(problem.out, expected, atol=.005, rtol=.005)
    metrics["relative_l2_limit"] = .005
    metrics["passed"] = metrics["passed"] and metrics.get("relative_l2", 1) <= .005
    metrics["guards_unchanged"] = bool(torch.isnan(problem.storage[[0, -1]]).all())
    metrics["passed"] = metrics["passed"] and metrics["guards_unchanged"]
    if repeats > 1:
        saved = problem.out.clone()
        metrics["repeated_bitwise_equal"] = True
        for _ in range(repeats - 1):
            fn()
            metrics["repeated_bitwise_equal"] &= torch.equal(saved, problem.out)
        metrics["passed"] &= metrics["repeated_bitwise_equal"]
    return metrics

