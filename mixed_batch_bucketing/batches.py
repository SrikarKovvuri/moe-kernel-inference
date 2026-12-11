"""Exact top-8 routes, shared expert-packed storage, and an assignment-order oracle."""

from collections import Counter
from dataclasses import dataclass

import mixed_setup  # noqa: F401

# isort: split

import torch
import torch.nn.functional as F
from phasemoe.routing import Routing, pack_routes
from problem import Problem
from workloads import fingerprint, real_routes

SYNTHETIC = {
    "requested": {1: 16, 2: 8, 4: 4, 8: 2},
    "wider": {1: 16, 2: 8, 4: 4, 8: 6, 16: 6, 32: 2},
    "homogeneous": {2: 32},
}


def synthetic_route(histogram, seed):
    """Allocate rows of each expert to distinct tokens around a cyclic token list."""
    counts = [size for size, number in histogram.items() for _ in range(number)]
    assignments = sum(counts)
    tokens = assignments // 8
    if len(counts) > 64 or assignments % 8 or not tokens or max(counts) > tokens:
        raise ValueError("Histogram must realize a top-8 route over at most 64 experts")
    gen = torch.Generator().manual_seed(seed)
    experts = torch.randperm(64, generator=gen).tolist()
    assigned = [[] for _ in range(tokens)]
    cursor = 0
    for expert, count in zip(experts, counts):
        for step in range(count):
            assigned[(cursor + step) % tokens].append(expert)
        cursor += count
    ids = torch.tensor(assigned)
    permutation = torch.rand(tokens, 8, generator=gen).argsort(dim=1)
    ids = ids.gather(1, permutation)
    # Positive top-8 slots outrank all unselected logits, so IDs form a feasible selection.
    logits = torch.full((tokens, 64), -4.0)
    logits.scatter_(1, ids, 1 + torch.rand(tokens, 8, generator=gen))
    scores = logits.softmax(dim=1).gather(1, ids)
    route = Routing(ids, scores, 64).validate()
    if route.top_k != 8:
        raise ValueError("Every token must have eight distinct experts")
    return route


@dataclass
class Workload:
    name: str
    route: Routing
    provenance: dict

    @property
    def counts(self):
        return torch.bincount(self.route.expert_ids.flatten(), minlength=64).tolist()

    def describe(self):
        counts = self.counts
        hist = dict(sorted(Counter(counts).items()))
        return {"name": self.name, "tokens": self.route.num_tokens, "assignments": sum(counts),
                "active_experts": sum(c > 0 for c in counts), "counts_by_expert": counts,
                "histogram_count_to_experts": hist, "nonempty_buckets": len([m for m in hist if m]),
                "route_sha256": fingerprint(self.route), "provenance": self.provenance}


def workloads():
    result = []
    for index, (name, histogram) in enumerate(SYNTHETIC.items()):
        seed = 4060 + index
        result.append(Workload(name, synthetic_route(histogram, seed),
                               {"kind": "synthetic feasible top-8", "route_seed": seed}))
    for path, route, provenance in real_routes():
        folder, stem = path.split("/")
        source = mixed_setup.ROOT / "investigation/inputs" / (path + ".json")
        result.append(Workload(folder + "/" + stem, route,
                               {"kind": "first-layer prefill", "capture": provenance,
                                "path": source.relative_to(mixed_setup.ROOT).as_posix(),
                                "file_sha256": mixed_setup.digest(source)}))
    if len(result) != 9:
        raise RuntimeError("Expected three synthetic workloads and all six stored traces")
    return result


def buckets(counts):
    return {m: tuple(e for e, count in enumerate(counts) if count == m)
            for m in sorted(set(counts)) if m > 0}


@dataclass
class Batch:
    problem: Problem
    inverse: torch.Tensor
    original_ids: torch.Tensor
    original_hidden: torch.Tensor

    def assignment_output(self):
        return self.problem.out.index_select(0, self.inverse)


def pack_batch(workload, weights, seed):
    route = workload.route
    meta = pack_routes(route)
    device = weights.device
    hidden = torch.randn(route.expert_ids.numel(), weights.shape[1],
                         generator=torch.Generator().manual_seed(seed + 700)).to(device, torch.bfloat16)
    counts = meta.counts.tolist()
    storage = torch.full((len(hidden) + 2, weights.shape[2]), float("nan"),
                         device=device, dtype=torch.bfloat16)
    p = Problem(hidden.index_select(0, meta.assignment_ids.to(device)), weights, counts, meta.offsets.to(device),
                torch.tensor([e for e, count in enumerate(counts) if count], device=device),
                storage, None, None)
    return Batch(p, meta.inverse.to(device), route.expert_ids.flatten(), hidden)


@torch.inference_mode()
def oracle(batch):
    """Reference starts from original token/slot activations and never reads packed row offsets."""
    device = batch.original_hidden.device
    expected = torch.empty(len(batch.original_ids), batch.problem.h, device=device, dtype=torch.float32)
    with torch.autocast(device.type, enabled=False):
        for expert in batch.original_ids.unique().tolist():
            rows = torch.where(batch.original_ids == expert)[0].to(device)
            projected = F.linear(batch.original_hidden[rows].float(), batch.problem.weights[expert].float().T)
            expected.index_copy_(0, rows, projected)
    return expected
