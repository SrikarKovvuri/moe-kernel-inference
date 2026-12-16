"""vLLM worker extension (`worker_extension_cls`) for the Qwen3 numerics study.

Importing it in the worker wraps `FlashInferFrostExperts.apply` and the sampler before
the model loads.

The MoE wrapper numbers decode steps at layer 0: a call with more than one token is the
prefill, step 0, and each one-token call after it is the next step, which produces
that output token. Following the plan set by `num_plan`, it can send a one-token call
to the CuTe-DSL experts instead of Frost, and while recording it keeps every layer's
inputs and output. Python runs only while a CUDA graph is captured, never when it
replays, so plans and MoE recording need `cudagraph_mode` NONE.

The sampler wrapper records log-probabilities of the raw logits. vLLM computes those
after the forward pass, outside CUDA graphs, so this also works in production graph
mode.
"""

import inspect
import json
import re
from collections import Counter

import torch

from .config import TOPK, use_frost

_LAYER = re.compile(r"layers\.(\d+)\.")
_S = dict(
    layers={}, modules={}, step=-1, plan={}, watch=[],
    record=False, capture=False, positions=None, full_at=frozenset(),
    logits=[], calls=[], paths=Counter(), templates={},
)
# The unwrapped methods, for re-running recorded inputs.
ORIGINAL = {}


def _note(logits, batch):
    pos = batch.positions[batch.logits_indices].tolist()
    keep = [i for i, p in enumerate(pos) if _S["positions"] is None or p in _S["positions"]]
    if not keep:
        return
    inputs = batch.input_ids[batch.logits_indices].tolist()
    lp = torch.log_softmax(logits[keep].float(), dim=-1)
    top = lp.topk(TOPK, dim=-1)
    watch = lp[:, _S["watch"]].cpu() if _S["watch"] else None
    for j, i in enumerate(keep):
        _S["logits"].append(dict(
            pos=pos[i], input=inputs[i], moe_step=_S["step"],
            top_ids=top.indices[j].int().cpu(), top_lp=top.values[j].cpu(),
            watch=None if watch is None else watch[j],
            full=lp[j].cpu() if pos[i] in _S["full_at"] else None,
        ))


def _install():
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (
        FlashInferCuteDSLSm90Experts,
    )
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_frost_moe import (
        FlashInferFrostExperts,
    )
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    frost_apply = FlashInferFrostExperts.apply
    cute_apply = FlashInferCuteDSLSm90Experts.apply
    sample = Sampler.__call__
    ORIGINAL.update(frost=frost_apply, cute=cute_apply, sample=sample)
    signature = inspect.signature(cute_apply)

    def apply(self, output, hidden_states, *args, **kwargs):
        layer = _S["layers"].get(id(self))
        tokens = hidden_states.shape[0]
        if layer == 0:
            _S["step"] = 0 if tokens > 1 else _S["step"] + 1
        step = _S["step"]
        run, path = frost_apply, "frost" if self.frost.handles(tokens) else "cutedsl"
        if layer is not None and tokens == 1 and not use_frost(_S["plan"], step, layer):
            run, path = cute_apply, "cutedsl"
        if _S["record"] and layer is not None:
            _S["paths"][step, path] += 1
        keep = _S["capture"] and layer is not None and (tokens == 1 or step == 0)
        if keep:
            bound = signature.bind(self, output, hidden_states, *args, **kwargs).arguments
            x = hidden_states.detach().clone()
        run(self, output, hidden_states, *args, **kwargs)
        if keep:
            _S["calls"].append(dict(
                step=step, layer=layer, path=path, x=x,
                ids=bound["topk_ids"].detach().clone(),
                w=bound["topk_weights"].detach().clone(),
                out=output.detach().clone(),
            ))
            if tokens == 1 and layer not in _S["templates"]:
                skip = ("self", "output", "hidden_states", "topk_ids", "topk_weights")
                _S["templates"][layer] = {k: v for k, v in bound.items() if k not in skip}

    def sampled(self, logits, input_batch):
        if _S["record"]:
            _note(logits, input_batch)
        return sample(self, logits, input_batch)

    FlashInferFrostExperts.apply = apply
    Sampler.__call__ = sampled


_install()


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.cpu()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu(v) for v in value]
    return value


class NumericsProbe:
    def num_setup(self, watch=()):
        """Maps each routed-experts module to its layer; returns what the engine runs."""
        layers, modules, experts = {}, {}, Counter()
        for name, module in self.get_model().named_modules():
            kernel = getattr(getattr(module, "quant_method", None), "moe_kernel", None)
            if kernel is None:
                continue
            fused = kernel.fused_experts
            experts[type(fused).__name__] += 1
            index = int(_LAYER.search(name).group(1))
            layers[id(fused)] = index
            modules[index] = (module, fused)
        _S.update(layers=layers, modules=modules, watch=list(watch), step=-1, plan={})
        frost = Counter()
        for _, fused in modules.values():
            path = getattr(fused, "frost", None)
            if path is not None:
                frost[f"{path.max_tokens}:{path.is_warm}"] += 1
        module = modules[0][0]
        return dict(experts=dict(experts), layers=len(modules), frost=dict(frost),
                    w13=list(module.w13_weight.shape), w2=list(module.w2_weight.shape))

    def num_plan(self, plan=None):
        _S["plan"] = dict(plan or {})
        return _S["plan"]

    def num_record(self, logits=True, moe=False, positions=None, full_at=()):
        """Starts recording log-probabilities (at `positions`, or every row), the kernel
        each MoE call ran per step, and with `moe` every layer's inputs and output."""
        _S.update(record=logits, capture=moe, logits=[], calls=[], paths=Counter(),
                  positions=None if positions is None else set(positions),
                  full_at=frozenset(full_at))

    def num_dump(self, path):
        """Stops recording and saves what was recorded since `num_record`."""
        data = dict(logits=_S["logits"], calls=_cpu(_S["calls"]),
                    paths=[[s, p, n] for (s, p), n in sorted(_S["paths"].items())])
        _S.update(record=False, capture=False, logits=[], calls=[], paths=Counter())
        torch.save(data, path)
        return dict(logits=len(data["logits"]), calls=len(data["calls"]))

    def num_tactics(self, path):
        """Frost's cached winner per layer and FlashInfer's autotuner cache."""
        frost = {}
        for index, (_, fused) in sorted(_S["modules"].items()):
            layer = getattr(getattr(fused, "frost", None), "_layer", None)
            if layer is not None:
                frost[index] = [dict(tokens=k[0], backend=r.backend_key, tactic=str(t))
                                for k, (r, t) in layer._winners.items()]
        try:
            from flashinfer.autotuner import AutoTuner

            cache = {str(k)[:600]: str(v)[:400] for k, v in AutoTuner.get().profiling_cache.items()}
        except Exception as exc:
            cache = f"{type(exc).__name__}: {exc}"[:400]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(frost=frost, autotuner=cache), f, indent=1)
        return dict(frost_layers=len(frost), autotuner=len(cache) if isinstance(cache, dict) else 0)

    def num_compare(self, captures, path, options):
        """Re-runs recorded MoE inputs through every kernel; see layers.py."""
        from vllm.config import set_current_vllm_config

        from .layers import compare

        with set_current_vllm_config(self.vllm_config):
            return compare(_S, captures, path, options)
