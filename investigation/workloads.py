"""Controlled mathematical stress tests and preserved real-route replay."""

import bootstrap

# isort: split


import json

import torch
from phasemoe.routing import Routing, synthetic_routing


def make_route(config, tokens, kind, seed=0):
    if kind in ("uniform", "balanced", "skewed"):
        return synthetic_routing(config, tokens, kind, seed)
    e, k = config.num_experts, config.top_k
    gen = torch.Generator().manual_seed(seed)
    probs = torch.randn(tokens, e, generator=gen).softmax(-1)
    if kind.startswith("mix_"):
        # Start with k heavy experts, replace q assignments by distinct new experts.
        q = int(kind.split("_")[1])
        if not 0 <= q <= min(e - k, tokens * k):
            raise ValueError("Replacement count exceeds available unique experts/assignments")
        ids = torch.arange(k).repeat(tokens, 1)
        ids.view(-1)[:q] = torch.arange(k, k + q)
    elif kind.startswith("active_"):
        active = int(kind.split("_")[1])
        if not k <= active <= e:
            raise ValueError("Active expert count must be between top-k and E")
        ids = torch.arange(tokens * k).view(tokens, k) % active
    elif kind == "longtail":
        population = torch.arange(1, e + 1).float().pow(-1.5)
        ids = torch.stack([torch.multinomial(population, k, replacement=False, generator=gen)
                           for _ in range(tokens)]) if tokens else torch.empty((0, k), dtype=torch.long)
    else:
        raise ValueError(kind)
    return Routing(ids.contiguous(), probs.gather(1, ids).contiguous(), e).validate()


def describe(route):
    counts = torch.bincount(route.expert_ids.cpu().flatten(), minlength=route.num_experts).double()
    active = counts[counts > 0]
    assignments = int(counts.sum())
    singleton = int((counts == 1).sum())
    mean, var = counts.mean(), counts.var(unbiased=False)
    return {"counts": counts.int().tolist(), "tokens": route.num_tokens,
            "assignments": assignments, "active_experts": len(active),
            "empty_experts": int((counts == 0).sum()), "singleton_experts": singleton,
            "singleton_expert_fraction_all": singleton / route.num_experts,
            "singleton_expert_fraction_active": singleton / max(1, len(active)),
            "singleton_assignment_fraction": singleton / max(1, assignments),
            "mean_all_experts": float(mean), "median_all_experts": float(counts.quantile(.5)),
            "mean_active_experts": float(active.mean()) if len(active) else 0.0,
            "median_active_experts": float(active.quantile(.5)) if len(active) else 0.0,
            "max_occupancy": int(counts.max()), "variance_all_experts": float(var),
            "standardized_third_moment": float(((counts - mean)**3).mean() / var.pow(1.5)) if var > 0 else 0.0}


def real_routes():
    for path in sorted((bootstrap.ROOT / "investigation/inputs").glob("*/probe-*-prefill.json")):
        data = json.loads(path.read_text())
        route = Routing(torch.tensor(data["expert_ids"]), torch.tensor(data["weights"]),
                        data["num_experts"]).validate()
        yield path.parent.name + "/" + path.stem, route, data["provenance"]


def fingerprint(route):
    import hashlib
    return hashlib.sha256(route.expert_ids.cpu().numpy().tobytes() +
                          route.weights.cpu().numpy().tobytes()).hexdigest()
