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


def routing(shape, tokens, seed):
    """Distinct uniform experts per token with softmax weights over the chosen logits."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(shape.experts, generator=g)[: shape.top_k] for _ in range(tokens)])
    logits = torch.randn(tokens, shape.top_k, generator=g)
    w = torch.softmax(logits, dim=-1)
    x = torch.randn(tokens, shape.hidden, generator=g).to(torch.bfloat16)
    return x.cuda(), w.float().cuda(), ids.to(torch.int32).cuda()
