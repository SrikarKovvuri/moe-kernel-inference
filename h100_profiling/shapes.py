"""Routed-expert geometries. Only the routed experts are timed; shared experts and
model-specific routers (DeepSeek-V3's grouped sigmoid top-k) are out of scope."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Shape:
    name: str
    experts: int
    top_k: int
    hidden: int
    inter: int
    renormalize: bool

    @property
    def expert_bytes(self):
        return 3 * self.hidden * self.inter * 2

    @property
    def layer_bytes(self):
        return self.experts * self.expert_bytes


SHAPES = {
    s.name: s
    for s in (
        Shape("olmoe", 64, 8, 2048, 1024, False),
        Shape("qwen3", 128, 8, 2048, 768, True),
        Shape("qwen35", 256, 8, 2048, 512, True),
        Shape("mixtral", 8, 2, 4096, 14336, True),
        Shape("dsv3", 256, 8, 7168, 2048, True),
    )
}
TOKENS = (1, 2, 4, 8)


def weights(shape, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    e, h, i = shape.experts, shape.hidden, shape.inter
    w13 = torch.empty(e, 2 * i, h, device="cuda", dtype=torch.bfloat16).normal_(0, 0.02, generator=g)
    w2 = torch.empty(e, h, i, device="cuda", dtype=torch.bfloat16).normal_(0, 0.02, generator=g)
    return w13, w2


def _values(shape, ids, g):
    tokens = ids.shape[0]
    logits = torch.randn(tokens, shape.top_k, generator=g)
    w = torch.softmax(logits, dim=-1)
    x = torch.randn(tokens, shape.hidden, generator=g).to(torch.bfloat16)
    return x.cuda(), w.float().cuda(), ids.to(torch.int32).cuda()


def routing(shape, tokens, seed):
    """Distinct uniform experts per token with softmax weights over the chosen logits."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(shape.experts, generator=g)[: shape.top_k] for _ in range(tokens)])
    return _values(shape, ids, g)


def overlap_levels(shape, tokens):
    """Distinct-expert counts from full sharing (top_k) to none (tokens * top_k)."""
    k, most = shape.top_k, min(shape.experts, tokens * shape.top_k)
    levels = {d for d in (k, 2 * k, 4 * k, 6 * k, 8 * k, most) if d <= most}
    if len(levels) < 3:
        levels.add((k + most) // 2)
    return sorted(levels)


def overlap_routing(shape, tokens, distinct, seed):
    """Exactly ``distinct`` experts in the batch, each used by at least one token and
    shared as evenly as possible. Every token still routes to top_k distinct experts."""
    k = shape.top_k
    g = torch.Generator().manual_seed(seed)
    pool = torch.randperm(shape.experts, generator=g)[:distinct]
    rows = []
    for t in range(tokens):
        row = pool[[(t * k + j) % distinct for j in range(k)]]
        rows.append(row[torch.randperm(k, generator=g)])
    return _values(shape, torch.stack(rows), g)


def real_cases(path=None):
    """Real Qwen3.5 decode routes, bundled by extract_routes.py."""
    import gzip
    import json
    import os
    from pathlib import Path

    path = path or os.environ.get("H100_ROUTES") or Path(__file__).with_name("routes") / "qwen35_decode.json.gz"
    with gzip.open(path, "rt") as f:
        return json.load(f)


def case_routing(shape, ids, tokens, seed):
    """The first ``tokens`` rows of one captured batch, with fresh activations."""
    g = torch.Generator().manual_seed(seed)
    return _values(shape, torch.tensor(ids[:tokens]), g)
