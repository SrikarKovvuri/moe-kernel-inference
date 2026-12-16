"""Per-layer kernel comparison on recorded MoE inputs, run inside the worker.

Every recorded one-token call at the requested steps goes through:
- CuTe-DSL: the vLLM experts' own `apply`, with the tactic production uses;
- the vLLM Frost wrapper, `FlashInferFrostExperts.apply`;
- Frost called directly on the CuTe-DSL layer's interleaved weights, the layout patch,
  forced to the wrapper's tactic;
- stock Frost on a canonical [up; gate] copy, forced to the same tactic, and at the
  tactic it picks when tuned on its own (it may also consider Tensor Core tactics,
  which the patch excludes for interleaved weights);
- vLLM's Triton experts on a canonical [gate; up] copy;
- a float64 reference with the same routing.

The output recorded during the replay is compared with the re-run of the kernel that
produced it, which checks that re-running reproduces production. At `tactic_steps`
every tactic valid for both Frost layouts is compared bit for bit, and at
`expert_steps` each routed expert runs alone (one-hot router weights).
"""

import torch

from .config import GROUP
from .kernels import bitwise, deinterleave, max_abs, reference, rel_l2


def _act(x, ids, w):
    from flashinfer.fused_moe import MoEActivationPack

    return MoEActivationPack(x, None, ids, w)


def _forced(layer, pack, x, ids, w, tactic):
    runner = layer.runners[0]
    inputs = runner.pack_inputs(_act(x, ids, w), pack)
    return runner.forward(inputs, tactic=tactic, **runner.launch_kwargs_for(inputs))


def _valid(layer, pack, x, ids, w):
    runner = layer.runners[0]
    return runner.get_valid_tactics(runner.pack_inputs(_act(x, ids, w), pack), None)


def _winner(layer, tokens):
    found = [t for k, (_, t) in layer._winners.items() if k[0] == tokens]
    return found[-1] if found else -1


def _packs(w13, w2):
    from flashinfer.fused_moe import FrostLowLatencyConfig, MoEWeightPack

    up, gate = deinterleave(w13)
    shared = MoEWeightPack()
    shared.prepare_for("frost_low_latency",
                       {"w1_weight": w13, "w2_weight": w2, "gated_weight_group_size": GROUP})
    canonical = MoEWeightPack()
    canonical.prepare_for("frost_low_latency", FrostLowLatencyConfig.prepare_bf16_weights(
        torch.cat((up, gate), 1).contiguous(), w2))
    return up, gate, shared, canonical


def _fresh(path):
    """A MoELayer configured exactly like the wrapper's, with no cached winners."""
    return type(path)(path.moe_config, path.max_tokens)._moe_layer()


class _Errors:
    def __init__(self):
        self.seen = {}

    def __call__(self, name, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            self.seen.setdefault(name, f"{type(exc).__name__}: {str(exc)[:400]}")
            return None


def _err(got, ref, fn=rel_l2):
    return None if got is None else fn(got, ref)


def _same(a, b):
    return None if a is None or b is None else bitwise(a, b)


def compare(state, captures, path, options):
    from flashinfer.autotuner import autotune
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    from .extension import ORIGINAL

    steps = set(options["steps"])
    tactic_steps = set(options.get("tactic_steps", ()))
    expert_steps = set(options.get("expert_steps", ()))
    calls = []
    for variant, file in captures.items():
        for c in torch.load(file)["records"]["calls"]:
            if c["x"].shape[0] == 1 and c["step"] in steps:
                calls.append(dict(c, variant=variant))
    safe = _Errors()
    rows, tactic_rows, expert_rows = [], [], []
    stock_layer = stock_tactic = None
    for index, (module, fused) in sorted(state["modules"].items()):
        mine = [c for c in calls if c["layer"] == index]
        if not mine:
            continue
        template = state["templates"][index]
        w13, w2 = module.w13_weight, module.w2_weight
        up, gate, shared, canonical = _packs(w13, w2)
        triton_w13 = torch.cat((gate, up), 1).contiguous()
        layer = _fresh(fused.frost)
        tactic = _winner(fused.frost._layer, 1)
        device = w13.device
        xs = torch.cat([c["x"] for c in mine]).to(device)
        ids = torch.cat([c["ids"] for c in mine]).to(device)
        ws = torch.cat([c["w"] for c in mine]).to(device)
        i32, wf = ids.int(), ws.float()
        if stock_layer is None:
            # Stock Frost tunes itself at one token, as the wrapper's layer did at startup.
            stock_layer = _fresh(fused.frost)
            with autotune(True):
                stock_layer(_act(xs[:1], i32[:1], wf[:1]), canonical)
            stock_tactic = _winner(stock_layer, 1)
        shared_valid = {str(t) for t in _valid(layer, shared, xs[:1], i32[:1], wf[:1])}
        both = [t for t in _valid(stock_layer, canonical, xs[:1], i32[:1], wf[:1])
                if str(t) in shared_valid]
        ref, each = reference(xs, ids, ws, up, gate, w2, per_expert=True)
        for n, c in enumerate(mine):
            s = slice(n, n + 1)
            x, r = xs[s], ref[s]

            def run(fn, i=ids[s], w=ws[s], x=x):
                out = torch.empty_like(x)
                fn(fused, out, x, **dict(template, topk_ids=i, topk_weights=w))
                return out

            cute = safe("cutedsl", run, ORIGINAL["cute"])
            wrapper = safe("wrapper", run, ORIGINAL["frost"])
            direct = safe("direct", _forced, layer, shared, x, i32[s], wf[s], tactic)
            stock = safe("stock", _forced, stock_layer, canonical, x, i32[s], wf[s], tactic)
            stock_tuned = safe("stock_tuned", _forced, stock_layer, canonical, x, i32[s], wf[s],
                               stock_tactic)
            triton = safe("triton", fused_experts, x, triton_w13, w2, ws[s], ids[s],
                          activation=MoEActivation.SILU)
            recorded = c["out"].to(device)
            rows.append(dict(
                variant=c["variant"], step=c["step"], layer=index, path=c["path"],
                tactic=str(tactic), stock_tactic=str(stock_tactic),
                cute=_err(cute, r), frost=_err(wrapper, r), direct=_err(direct, r),
                stock=_err(stock, r), stock_tuned=_err(stock_tuned, r), triton=_err(triton, r),
                frost_vs_cute=None if cute is None else _err(wrapper, cute),
                triton_vs_cute=None if cute is None else _err(triton, cute),
                cute_max_abs=_err(cute, r, max_abs), frost_max_abs=_err(wrapper, r, max_abs),
                triton_max_abs=_err(triton, r, max_abs),
                patch_bitwise=_same(direct, stock), wrapper_bitwise=_same(wrapper, direct),
                recorded_bitwise=_same(recorded, cute if c["path"] == "cutedsl" else wrapper),
                stock_tuned_bitwise=_same(stock_tuned, stock),
                ref_norm=float(r.norm()),
            ))
            if c["step"] in tactic_steps:
                for t in both:
                    a = safe("tactic", _forced, layer, shared, x, i32[s], wf[s], t)
                    b = safe("tactic", _forced, stock_layer, canonical, x, i32[s], wf[s], t)
                    tactic_rows.append(dict(variant=c["variant"], step=c["step"], layer=index,
                                            tactic=str(t), bitwise=_same(a, b),
                                            error=_err(a, r)))
            if c["step"] in expert_steps:
                for slot in range(ids.shape[1]):
                    one = torch.zeros_like(ws[s])
                    one[0, slot] = 1
                    e = each[s, slot]
                    expert_rows.append(dict(
                        variant=c["variant"], step=c["step"], layer=index, slot=slot,
                        expert=int(ids[n, slot]), weight=float(ws[n, slot]),
                        cute=_err(safe("cutedsl", run, ORIGINAL["cute"], w=one), e),
                        frost=_err(safe("direct", _forced, layer, shared, x, i32[s],
                                        one.float(), tactic), e),
                        triton=_err(safe("triton", fused_experts, x, triton_w13, w2, one,
                                         ids[s], activation=MoEActivation.SILU), e)))
        del up, gate, shared, canonical, triton_w13, layer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    result = dict(rows=rows, tactics=tactic_rows, experts=expert_rows,
                  stock_tactic=str(stock_tactic), errors=safe.seen)
    torch.save(result, path)
    return dict(rows=len(rows), tactics=len(tactic_rows), experts=len(expert_rows),
                stock_tactic=result["stock_tactic"], errors=safe.seen,
                patch_bitwise=sum(bool(r["patch_bitwise"]) for r in rows),
                wrapper_bitwise=sum(bool(r["wrapper_bitwise"]) for r in rows),
                recorded_bitwise=sum(bool(r["recorded_bitwise"]) for r in rows))
