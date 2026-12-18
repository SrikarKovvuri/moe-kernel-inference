"""Pre-flight without a GPU, in the job's image: the hooks wrap the pinned vLLM's MoE and
sampler entry points with the signatures they assume, the FlashInfer calls exist, the
engine arguments parse, trace replay accepts e2e1's tokens, and agree-0 tokenizes to
e2e1's prompt length. Prints the tokens around the split for the record."""

import inspect
import json

import torch


def main():
    from flashinfer.autotuner import autotune  # noqa: F401
    from flashinfer.fused_moe import FrostLowLatencyConfig, MoEActivationPack, MoEWeightPack  # noqa: F401
    from transformers import AutoTokenizer
    from vllm import LLM  # noqa: F401
    from vllm.config import CompilationConfig
    from vllm.config.compilation import CUDAGraphMode
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (
        FlashInferCuteDSLSm90Experts,
    )
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_frost_moe import (
        FlashInferFrostExperts,
        FrostDecodePath,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        interleave_w13_up_gate_for_flashinfer_cutedsl_sm90 as vllm_interleave,
    )
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    from . import analysis, extension, layers, run  # noqa: F401
    from .config import (
        ARMS,
        FROST_TOKEN,
        MODEL,
        PROMPT_ID,
        PROMPT_TOKENS,
        SPLIT,
        STOCK_TOKEN,
        VARIANTS,
        engine_options,
        sweeps,
    )
    from .kernels import deinterleave, interleave

    out = {}
    assert FlashInferFrostExperts.apply is not extension.ORIGINAL["frost"]
    assert Sampler.__call__ is not extension.ORIGINAL["sample"]
    names = list(inspect.signature(FlashInferCuteDSLSm90Experts.apply).parameters)
    assert names == list(inspect.signature(extension.ORIGINAL["frost"]).parameters), names
    assert {"w1", "w2", "topk_weights", "topk_ids"} <= set(names)
    assert list(inspect.signature(extension.ORIGINAL["sample"]).parameters)[:3] == [
        "self", "logits", "input_batch"]
    sampler_src = inspect.getsource(extension.ORIGINAL["sample"])
    assert "input_batch.positions[input_batch.logits_indices]" in sampler_src
    path_src = inspect.getsource(FrostDecodePath)
    for attr in ("self.moe_config", "self.max_tokens", "self._layer", "def _moe_layer",
                 "def handles", "def is_warm"):
        assert attr in path_src, attr
    assert "gated_weight_group_size" in inspect.signature(
        FrostLowLatencyConfig.prepare_bf16_weights).parameters
    assert "activation" in inspect.signature(fused_experts).parameters
    w13 = torch.randn(3, 4 * 32, 16).to(torch.bfloat16)
    assert torch.equal(vllm_interleave(w13), interleave(w13))
    up, gate = deinterleave(vllm_interleave(w13))
    assert torch.equal(up, w13[:, 64:]) and torch.equal(gate, w13[:, :64])

    for arm in ARMS:
        EngineArgs(**engine_options(arm))
    replay = engine_options("frost", graphs=False, trace=True, memory=0.80)
    args = EngineArgs(**replay)
    assert args.enable_trace_replay
    assert CompilationConfig(**replay["compilation_config"]).cudagraph_mode == CUDAGraphMode.NONE
    try:
        out["model_config"] = str(args.create_model_config().architectures)
    except Exception as exc:  # platform detection can fail without a GPU
        out["model_config"] = f"{type(exc).__name__}: {str(exc)[:300]}"

    stock, frost = run.e2e1_trace()
    SamplingParams(temperature=0.0, max_tokens=SPLIT + 1, ignore_eos=True, logprobs=1,
                   trace_decode_token_ids=stock[:SPLIT + 1])
    tok = AutoTokenizer.from_pretrained(MODEL)
    text = run.PROMPTS[PROMPT_ID]
    ids = tok(text).input_ids
    assert len(ids) == PROMPT_TOKENS, ids
    out.update(
        prompt=text, prompt_ids=ids,
        prefix_tail=tok.decode(stock[SPLIT - 16:SPLIT]),
        stock_token=tok.decode([STOCK_TOKEN]), frost_token=tok.decode([FROST_TOKEN]),
        stock_after=tok.decode(stock[SPLIT:SPLIT + 16]),
        frost_after=tok.decode(frost[SPLIT:SPLIT + 16]),
        variants=list(VARIANTS), sweeps=len(sweeps()), split_position=run.position(SPLIT),
    )
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
