"""Expert-only callables that consume precomputed routing.

vLLM backends are built through FusedMoEFactory with the oracle restricted to one
backend, then called exactly as UnquantizedFusedMoEMethod.forward_native calls the
kernel. Triton variants and the CuTeDSL finalize option are applied only while a
graph is captured; replays never re-enter Python.
"""

import inspect
import tempfile
import textwrap
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

_cfg = None
_layers = 0

TRITON_VARIANTS = ("triton_shipped", "triton_tuned", "triton_fc2", "triton_swapab")
CUTEDSL_VARIANTS = ("cutedsl", "cutedsl_fused_finalize")
VLLM_ARMS = (*CUTEDSL_VARIANTS, "cutlass", *TRITON_VARIANTS, "fp8_triton")
COLONELS_VARIANTS = ("colonels", "colonels_gemv", "colonels_tc", "colonels_copy")
FI_ARMS = (*CUTEDSL_VARIANTS, *COLONELS_VARIANTS, "frost")
FROST_IL_ARMS = ("frost_il", "frost_il_out")


def init():
    global _cfg
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized

    _cfg = VllmConfig()
    with set_current_vllm_config(_cfg):
        if not torch.distributed.is_initialized():
            store = Path(tempfile.mkdtemp(prefix="h100-rank-"), "init").as_uri()
            init_distributed_environment(1, 0, store, 0)
            initialize_model_parallel(1, 1)
        if not is_workspace_manager_initialized():
            init_workspace_manager(torch.device("cuda"))


def release():
    """Drops the layers vLLM registered by prefix, so a batch's weights can be freed."""
    import gc

    ctx = getattr(_cfg.compilation_config, "static_forward_context", None) if _cfg else None
    if ctx:
        for k in [k for k in ctx if k.startswith("model.layers.")]:
            del ctx[k]
    gc.collect()
    torch.cuda.empty_cache()


@contextmanager
def context(tokens):
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    with set_current_vllm_config(_cfg), set_forward_context(None, _cfg, num_tokens=tokens):
        yield


class Inputs:
    """Persistent buffers that captured graphs read; refill them between groups."""

    def __init__(self, shape, tokens):
        self.x = torch.zeros(tokens, shape.hidden, device="cuda", dtype=torch.bfloat16)
        self.w = torch.zeros(tokens, shape.top_k, device="cuda", dtype=torch.float32)
        self.ids = torch.zeros(tokens, shape.top_k, device="cuda", dtype=torch.int32)

    def load(self, x, w, ids):
        self.x.copy_(x)
        self.w.copy_(w)
        self.ids.copy_(ids)


def vllm_layer(shape, backend, w13, w2):
    global _layers
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.fused_moe.oracle import unquantized as uq

    _layers += 1
    only = [uq.UnquantizedMoeBackend[backend]]
    with (
        set_current_vllm_config(_cfg),
        patch.object(uq, "_get_priority_backends", return_value=only),
        torch.device("cuda"),
    ):
        runner = FusedMoEFactory(
            num_experts=shape.experts,
            top_k=shape.top_k,
            hidden_size=shape.hidden,
            intermediate_size=shape.inter,
            params_dtype=torch.bfloat16,
            renormalize=shape.renormalize,
            prefix=f"model.layers.{_layers}.mlp",
            activation="silu",
            has_bias=False,
        )
        ex = runner.routed_experts
        if ex.w13_weight.shape != w13.shape or ex.w2_weight.shape != w2.shape:
            raise RuntimeError(f"Padded layout {tuple(ex.w13_weight.shape)} for {backend}")
        if backend == "TRITON" and w13.is_cuda:
            # Triton keeps the checkpoint layout, so it can alias the base tensors.
            ex.w13_weight.data = w13
            ex.w2_weight.data = w2
            torch.cuda.empty_cache()
        else:
            # replace_parameter copies converted layouts into the parameter's storage.
            ex.w13_weight.data.copy_(w13)
            ex.w2_weight.data.copy_(w2)
        ex.quant_method.process_weights_after_loading(ex)
        runner.process_weights_after_loading()
    chosen = ex.quant_method.unquantized_backend.name
    if chosen != backend:
        raise RuntimeError(f"Oracle chose {chosen} instead of {backend}")
    return runner, ex


class VllmArm:
    def __init__(self, runner, ex, inp, capture=nullcontext, autotune=False):
        self.runner, self.ex, self.inp = runner, ex, inp
        self.capture, self.autotune = capture, autotune
        self.kernel = type(ex.quant_method.moe_kernel.fused_experts).__name__

    def __call__(self):
        i = self.inp
        return self.ex.quant_method.apply(self.ex, i.x, i.w, i.ids, None, None)

    def warm(self):
        with self.capture():
            if self.autotune:
                from flashinfer import autotune

                with autotune(True):
                    self()
            self()
        torch.cuda.synchronize()


# Triton variants -----------------------------------------------------------


_swapab = None


def _swapab_invoke():
    """invoke_fused_moe_triton_kernel with swap-AB opened for BF16: the launcher gate
    (FP8-only upstream) and the unquantized tl.dot, which must become dot(b, a).
    Triton needs a real source file, so the patched pair is written as a module."""
    global _swapab
    if _swapab is not None:
        return _swapab
    import importlib.util

    from vllm.model_executor.layers.fused_moe import fused_moe

    def patched(src, before, after):
        if src.count(before) != 1:
            raise RuntimeError(f"Upstream changed near {before!r}")
        return src.replace(before, after)

    kernel = textwrap.dedent(inspect.getsource(fused_moe.fused_moe_kernel.fn))
    kernel = patched(
        kernel,
        "        else:\n            accumulator += tl.dot(a, b)\n        if not USE_TD:",
        "        elif SWAP_AB:\n            accumulator += tl.dot(b, a)\n"
        "        else:\n            accumulator += tl.dot(a, b)\n        if not USE_TD:",
    )
    invoke = textwrap.dedent(inspect.getsource(fused_moe.invoke_fused_moe_triton_kernel))
    invoke = patched(
        invoke,
        "    if use_fp8_w8a8:\n        SWAP_AB = enable_swap_ab(",
        "    if True:\n        SWAP_AB = enable_swap_ab(",
    )
    path = Path(tempfile.mkdtemp(prefix="swapab-")) / "swapab_moe.py"
    path.write_text(
        "from vllm.model_executor.layers.fused_moe import fused_moe as _src\n"
        "globals().update({k: v for k, v in vars(_src).items() if not k.startswith('__')})\n\n"
        f"{kernel}\n\n{invoke}\n"
    )
    spec = importlib.util.spec_from_file_location("swapab_moe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _swapab = mod.invoke_fused_moe_triton_kernel
    return _swapab


@contextmanager
def triton_variant(shape, fc1=None, fc2=None, swapab=False):
    from vllm.model_executor.layers.fused_moe import fused_moe, override_config
    from vllm.model_executor.layers.fused_moe.experts import triton_moe as tm

    saved = tm.invoke_fused_moe_triton_kernel
    base = _swapab_invoke() if swapab else fused_moe.invoke_fused_moe_triton_kernel

    def invoke(*args, **kwargs):
        if fc2 is not None and args[1].size(2) == shape.inter:
            args = (*args[:11], dict(fc2), *args[12:])
        return base(*args, **kwargs)

    tm.invoke_fused_moe_triton_kernel = invoke
    try:
        with override_config(dict(fc1)) if fc1 else nullcontext():
            yield
    finally:
        tm.invoke_fused_moe_triton_kernel = saved


def shipped_config(shape, tokens):
    from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config

    w1 = (shape.experts, 2 * shape.inter, shape.hidden)
    w2 = (shape.experts, shape.hidden, shape.inter)
    return dict(try_get_optimal_moe_config(w1, w2, shape.top_k, None, tokens))


def candidates(block_m):
    out = []
    for n in (32, 64, 128, 256):
        for k in (64, 128, 256):
            for warps in (4, 8):
                for stages in (3, 4, 5):
                    if k == 256 and (stages > 3 or n == 256):
                        continue
                    out.append(
                        dict(
                            BLOCK_SIZE_M=block_m,
                            BLOCK_SIZE_N=n,
                            BLOCK_SIZE_K=k,
                            GROUP_SIZE_M=1,
                            num_warps=warps,
                            num_stages=stages,
                        )
                    )
    return out


# CuTeDSL finalize option ----------------------------------------------------


@contextmanager
def fused_finalize():
    from vllm.model_executor.layers.fused_moe.experts import flashinfer_cutedsl_sm90_moe as cm

    original = cm.flashinfer_cute_dsl_fused_moe_bf16

    def forced(*args, **kwargs):
        kwargs["use_fused_finalize"] = True
        return original(*args, **kwargs)

    cm.flashinfer_cute_dsl_fused_moe_bf16 = forced
    try:
        yield
    finally:
        cm.flashinfer_cute_dsl_fused_moe_bf16 = original


# FP8 per-tensor W8A8 Triton --------------------------------------------------


class Fp8Arm:
    """vLLM's FP8 Triton path with per-expert weight scales and dynamic per-tensor
    activation scales, as a yardstick for halving the weight bytes."""

    kernel = "fused_experts_impl[fp8_w8a8]"

    def __init__(self, shape, w13, w2, inp):
        def quant(w):
            s = w.abs().amax(dim=(1, 2)).float() / 448.0
            q = torch.empty_like(w, dtype=torch.float8_e4m3fn)
            for e in range(w.shape[0]):
                q[e] = (w[e].float() / s[e]).to(torch.float8_e4m3fn)
            return q, s

        self.w13, self.s13 = quant(w13)
        self.w2, self.s2 = quant(w2)
        self.inp, self.shape = inp, shape
        self.capture, self.autotune = nullcontext, False

    def __call__(self):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

        i = self.inp
        return fused_experts_impl(
            i.x,
            self.w13,
            self.w2,
            i.w,
            i.ids,
            activation="silu",
            use_fp8_w8a8=True,
            w1_scale=self.s13,
            w2_scale=self.s2,
        )

    def warm(self):
        self()
        torch.cuda.synchronize()


# FlashInfer unified-API backends (not wired into the pinned vLLM) -------------


def canonical_w13(shape, w13):
    """vLLM's w13 is [gate; up]; FlashInfer's canonical input is [up, gate]. Built
    expert by expert on the GPU so host-resident base weights need no host copy."""
    i = shape.inter
    out = torch.empty(w13.shape, device="cuda", dtype=w13.dtype)
    for e in range(w13.shape[0]):
        out[e, :i].copy_(w13[e, i:])
        out[e, i:].copy_(w13[e, :i])
    return out


class FiArm:
    """One MoELayer restricted to one backend config, called with precomputed routing.
    ``copy`` adds the output copy vLLM's modular experts interface would need;
    ``inplace`` instead passes a persistent output buffer per token count."""

    def __init__(self, shape, layer, weights, inp, kernel, copy=False, inplace=False):
        self.shape, self.layer, self.weights, self.inp = shape, layer, weights, inp
        self.kernel, self.copy, self.inplace = kernel, copy, inplace
        self.capture, self.autotune = nullcontext, True
        self.buffers = {}

    @staticmethod
    def make_layer(shape, backend):
        from flashinfer.fused_moe import (
            BackendOptions, ExpertConfig, MoEConfig, MoELayer, QuantConfig, RoutingConfig, SwiGLU,
        )

        e = shape.experts
        return MoELayer(MoEConfig(
            routing=RoutingConfig(num_experts=e, top_k=shape.top_k),
            quant=QuantConfig(),
            experts=ExpertConfig(
                intermediate_size=shape.inter, local_num_experts=e,
                local_expert_offset=0, num_fused_shared_experts=0,
            ),
            activation=SwiGLU(),
            backend=BackendOptions(candidates=(backend,)),
        ))

    def __call__(self):
        from flashinfer.fused_moe import MoEActivationPack

        i = self.inp
        out = None
        if self.inplace:
            out = self.buffers.get(i.x.shape[0])
            if out is None:
                out = self.buffers[i.x.shape[0]] = torch.empty_like(i.x)
        y = self.layer(MoEActivationPack(i.x, None, i.ids, i.w, output=out), self.weights)
        if self.copy:
            out = torch.empty_like(i.x)
            out.copy_(y)
            return out
        return y

    def warm(self):
        from flashinfer.autotuner import autotune

        with autotune(True):
            self()
        self()
        torch.cuda.synchronize()

    def winners(self):
        return [
            dict(key=str(k), backend=r.backend_key, tactic=str(t))
            for k, (r, t) in self.layer._winners.items()
        ]


def colonels_weights(shape, w13, w2):
    from flashinfer.fused_moe import ColonelsBf16Config, MoEWeightPack, SwiGLU

    canonical = canonical_w13(shape, w13)
    pack = MoEWeightPack()
    pack.prepare_for("colonels_bf16", ColonelsBf16Config.prepare_weights(
        canonical, w2.cuda(), num_local_experts=shape.experts, hidden_size=shape.hidden,
        intermediate_size=shape.inter, activation=SwiGLU(),
    ))
    del canonical
    torch.cuda.empty_cache()
    return pack


def colonels_arm(shape, pack, inp, variant):
    """``colonels`` searches the whole catalogue as shipped (GEMV only at <=16 tokens);
    ``colonels_gemv`` and ``colonels_tc`` restrict it to one kernel family."""
    from flashinfer.fused_moe import ColonelsBf16Config, get_colonels_tactics

    tactics = ()
    if variant in ("gemv", "tc"):
        every = get_colonels_tactics(90)
        tactics = tuple(t for t in every if (t.variant == "bf16_gemv") == (variant == "gemv"))
    layer = FiArm.make_layer(shape, ColonelsBf16Config(tactics=tactics))
    return FiArm(shape, layer, pack, inp, f"flashinfer.colonels_bf16[{variant}]", copy=variant == "copy")


def frost_arm(shape, w13, w2, inp):
    from flashinfer.fused_moe import FrostLowLatencyConfig, MoEWeightPack

    canonical = canonical_w13(shape, w13)
    pack = MoEWeightPack()
    pack.prepare_for("frost_low_latency", FrostLowLatencyConfig.prepare_bf16_weights(canonical, w2.cuda()))
    del canonical
    torch.cuda.empty_cache()
    layer = FiArm.make_layer(shape, FrostLowLatencyConfig(max_num_tokens=8))
    return FiArm(shape, layer, pack, inp, "flashinfer.frost_low_latency[bf16]")


def frost_il_arm(shape, ex, inp, inplace=False):
    """Frost reading the vLLM CuTeDSL layer's own tensors: its [up 32 | gate 32] w13
    and its w2, registered without a copy (needs the gated_weight_group_size patch)."""
    from flashinfer.fused_moe import FrostLowLatencyConfig, MoEWeightPack

    pack = MoEWeightPack()
    pack.prepare_for("frost_low_latency", {
        "w1_weight": ex.w13_weight.data,
        "w2_weight": ex.w2_weight.data,
        "gated_weight_group_size": 32,
    })
    layer = FiArm.make_layer(shape, FrostLowLatencyConfig(max_num_tokens=8))
    kernel = "flashinfer.frost_low_latency[bf16,cutedsl-w13" + (",output]" if inplace else "]")
    return FiArm(shape, layer, pack, inp, kernel, inplace=inplace)


def reference(shape, w13, w2, x, w, ids):
    """FP32 routed SwiGLU experts, for a sanity bound on every arm's output.
    Grouped by expert so prefill-sized batches stay cheap."""
    i = shape.inter
    out = torch.zeros(x.shape[0], shape.hidden, device="cuda", dtype=torch.float32)
    xf = x.to("cuda", torch.float32)
    flat = ids.to("cuda").flatten().long()
    tokens = torch.arange(x.shape[0], device="cuda").repeat_interleave(shape.top_k)
    scale = w.to("cuda", torch.float32).flatten()
    for e in flat.unique().tolist():
        sel = (flat == e).nonzero().squeeze(1)
        t = tokens[sel]
        h = xf[t] @ w13[e].to("cuda", torch.float32).T
        act = torch.nn.functional.silu(h[:, :i]) * h[:, i:]
        out.index_add_(0, t, scale[sel, None] * (act @ w2[e].to("cuda", torch.float32).T))
    return out
