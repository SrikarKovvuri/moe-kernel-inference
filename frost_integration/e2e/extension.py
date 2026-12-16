"""vLLM worker extension (`worker_extension_cls`) recording which kernel ran each MoE call.

Importing this module in the worker wraps the CuTeDSL experts' `apply` and Frost's
`run` before the model loads. Python runs only while a CUDA graph is captured, never
when it replays, so captured calls show which kernel each graph size baked in, and
uncaptured calls show what ran outside graphs. Both arms carry the same wrappers.

It also counts the kernel compilations vLLM's JIT monitor reports, which it does only
after warmup, so any count means a trial compiled. With FROST_E2E_PRECOMPILE=1 (a pinned
autotune store, where FlashInfer profiles nothing and so compiles only the tactic its
dummy forward runs), every token bucket runs once right after FlashInfer's autotune pass,
before graph capture and before the monitor starts.
"""

import os
import time
from collections import Counter

import torch

_CAPTURED = Counter()
_EAGER = Counter()
_JIT = Counter()
_PRECOMPILE = {}


def _note(path, tokens):
    capturing = torch.cuda.is_current_stream_capturing()
    (_CAPTURED if capturing else _EAGER)[path, int(tokens)] += 1


def _install():
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (
        FlashInferCuteDSLSm90Experts,
    )

    apply = FlashInferCuteDSLSm90Experts.apply

    def counted_apply(self, output, hidden_states, *args, **kwargs):
        _note("cutedsl", hidden_states.shape[0])
        return apply(self, output, hidden_states, *args, **kwargs)

    FlashInferCuteDSLSm90Experts.apply = counted_apply
    try:
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_frost_moe import (
            FrostDecodePath,
        )
    except ImportError:
        return
    run = FrostDecodePath.run

    def counted_run(self, output, hidden_states, *args, **kwargs):
        _note("frost", hidden_states.shape[0])
        return run(self, output, hidden_states, *args, **kwargs)

    FrostDecodePath.run = counted_run


def _install_jit_counter():
    from vllm.utils import jit_monitor

    handle = jit_monitor._handle_jit_event

    def counted_jit_event(**kwargs):
        _JIT[kwargs.get("backend"), kwargs.get("event"), kwargs.get("fn_name")] += 1
        return handle(**kwargs)

    jit_monitor._handle_jit_event = counted_jit_event


def _precompile(runner):
    import vllm.utils.flashinfer as fi_utils

    t0 = time.monotonic()
    buckets = fi_utils.flashinfer_get_hybrid_num_tokens_buckets(
        runner.scheduler_config.max_num_batched_tokens)
    with torch.inference_mode():
        for n in buckets:
            runner._dummy_run(num_tokens=n, skip_eplb=True, is_profile=True)
    torch.cuda.synchronize()
    _PRECOMPILE.update(buckets=list(buckets), seconds=time.monotonic() - t0)


def _install_precompile():
    from vllm.model_executor.warmup import kernel_warmup

    autotune = kernel_warmup.flashinfer_autotune

    def autotune_then_precompile(runner, *args, **kwargs):
        autotune(runner, *args, **kwargs)
        _precompile(runner)

    kernel_warmup.flashinfer_autotune = autotune_then_precompile


_install()
_install_jit_counter()
if os.environ.get("FROST_E2E_PRECOMPILE") == "1":
    _install_precompile()


def _rows(counter):
    return [dict(path=p, tokens=t, calls=n) for (p, t), n in sorted(counter.items())]


class FrostProbe:
    def frost_status(self):
        experts = Counter()
        cutoffs = Counter()
        warm = Counter()
        for module in self.get_model().modules():
            kernel = getattr(getattr(module, "quant_method", None), "moe_kernel", None)
            if kernel is None:
                continue
            fused = kernel.fused_experts
            experts[type(fused).__name__] += 1
            frost = getattr(fused, "frost", None)
            if frost is not None:
                cutoffs[frost.max_tokens] += 1
                warm[frost.is_warm] += 1
        cache = self.cache_config
        return dict(
            kv=dict(num_gpu_blocks=cache.num_gpu_blocks, block_size=cache.block_size),
            experts=dict(experts),
            frost_max_tokens={str(k): v for k, v in cutoffs.items()},
            frost_warm={str(k): v for k, v in warm.items()},
            captured=_rows(_CAPTURED),
            eager=_rows(_EAGER),
            jit=[dict(backend=b, event=e, fn=f, count=n) for (b, e, f), n in sorted(
                _JIT.items(), key=str)],
            precompile=dict(_PRECOMPILE),
            torch_memory=dict(
                allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
                max_allocated=torch.cuda.max_memory_allocated(),
                max_reserved=torch.cuda.max_memory_reserved(),
            ),
        )

    def frost_reset(self):
        _EAGER.clear()

    def frost_jit(self):
        """Compilations the JIT monitor has reported so far, by backend and kernel."""
        return {f"{b}/{f}": n for (b, _, f), n in _JIT.items()}

    def frost_profile(self, start):
        """Starts a CUDA-only torch profiler, or stops it and returns kernel counts."""
        from torch.profiler import ProfilerActivity, profile

        try:
            if start:
                self._frost_prof = profile(activities=[ProfilerActivity.CUDA])
                self._frost_prof.start()
                return None
            prof, self._frost_prof = self._frost_prof, None
            prof.stop()
            rows = [dict(name=e.key, count=e.count,
                         device_us=getattr(e, "device_time_total", 0.0))
                    for e in prof.key_averages()]
            return sorted(rows, key=lambda r: -r["device_us"])[:60]
        except Exception as exc:
            return dict(error=f"{type(exc).__name__}: {str(exc)[:300]}")
