"""Weight layouts, the high-precision MoE reference and error metrics. Torch only, so
they run on CPU tensors in the tests and on GPU tensors inside the worker."""

import torch

from .config import GROUP


def interleave(w13, group=GROUP):
    """vLLM's `interleave_w13_up_gate_for_flashinfer_cutedsl_sm90`: `[gate; up]` rows
    `[E, 2I, H]` become `[up 0:G | gate 0:G | up G:2G | ...]`. Here for the tests."""
    experts, rows, hidden = w13.shape
    inter = rows // 2
    gate = w13[:, :inter].reshape(experts, inter // group, group, hidden)
    up = w13[:, inter:].reshape(experts, inter // group, group, hidden)
    return torch.stack((up, gate), dim=2).reshape(experts, rows, hidden)


def deinterleave(w13, group=GROUP):
    """The `up` and `gate` halves `[E, I, H]` of a CuTe-DSL interleaved w13."""
    experts, rows, hidden = w13.shape
    blocks = w13.reshape(experts, rows // (2 * group), 2, group, hidden)
    up = blocks[:, :, 0].reshape(experts, rows // 2, hidden)
    gate = blocks[:, :, 1].reshape(experts, rows // 2, hidden)
    return up, gate


def reference(x, ids, weights, up, gate, down, dtype=torch.float64, per_expert=False):
    """Routed SwiGLU experts in `dtype`: `sum_k w_k * down_e(silu(gate_e x) * up_e x)`.

    x is [N, H], ids and weights [N, k]; up and gate are [E, I, H] and down [E, H, I].
    Each routed expert is upcast once and applied to every row routed to it. With
    `per_expert`, also returns the unweighted expert outputs [N, k, H].
    """
    rows, k = ids.shape
    out = torch.zeros(rows, x.shape[1], dtype=dtype, device=x.device)
    each = torch.zeros(rows, k, x.shape[1], dtype=dtype, device=x.device) if per_expert else None
    xd = x.to(dtype)
    ids = ids.long()
    for e in ids.unique().tolist():
        row, slot = (ids == e).nonzero(as_tuple=True)
        h = xd[row]
        act = torch.nn.functional.silu(h @ gate[e].to(dtype).T) * (h @ up[e].to(dtype).T)
        y = act @ down[e].to(dtype).T
        out.index_add_(0, row, weights[row, slot].to(dtype)[:, None] * y)
        if per_expert:
            each[row, slot] = y
    return (out, each) if per_expert else out


def rel_l2(got, ref):
    ref = ref.double()
    return float((got.double() - ref).norm() / ref.norm().clamp_min(1e-300))


def max_abs(got, ref):
    return float((got.double() - ref.double()).abs().max())


def bitwise(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
