"""Pre-flight without a GPU: the worker extension wraps the pinned vLLM's MoE paths and
JIT monitor, both arms' engine arguments parse, and every request plan builds from the
staged weights. Models not staged yet are reported and skipped."""

import json
import os
from pathlib import Path

os.environ["FROST_E2E_PRECOMPILE"] = "1"

from vllm.config import KernelConfig  # noqa: E402
from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (  # noqa: E402
    FlashInferCuteDSLSm90Experts,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_frost_moe import (  # noqa: E402
    FrostDecodePath,
    frost_max_tokens,
)
from vllm.model_executor.warmup import kernel_warmup  # noqa: E402
from vllm.utils import jit_monitor  # noqa: E402

# Importing extension installs the wrappers.
from . import extension, reduce, run, tactics, telemetry  # noqa: E402, F401
from .deploy import engine_options  # noqa: E402
from .workload import ARMS, MODELS, agreement, cell, cells, gsm8k  # noqa: E402


def qwen35_cutoff(path):
    """The backend's Frost cutoff for Qwen3.5's expert shape, from its config."""
    from types import SimpleNamespace

    text = json.loads(Path(path, "config.json").read_text())["text_config"]
    cfg = SimpleNamespace(intermediate_size_per_partition=text["moe_intermediate_size"],
                          num_experts=text["num_experts"])
    return frost_max_tokens(cfg)


def qwen35_model_config():
    """Resolves Qwen3.5 through the pinned vLLM's model registry from its small config
    files alone, with the engine options the Frost arm would use."""
    from huggingface_hub import snapshot_download

    m = MODELS["qwen35"]
    path = snapshot_download(m["repo"], revision=m["revision"], local_dir="/tmp/qwen35-config",
                             allow_patterns=["*.json", "*.txt", "*.jinja"])
    cfg = AsyncEngineArgs(**dict(engine_options("qwen35", "frost"), model=path)
                          ).create_model_config()
    text = cfg.hf_text_config
    kinds = getattr(text, "layer_types", [])
    full = kinds.count("full_attention")
    kv_bytes = full * 2 * text.num_key_value_heads * text.head_dim * 2
    return dict(architectures=cfg.architectures, architecture=cfg.architecture,
                is_hybrid=cfg.is_hybrid, max_model_len=cfg.max_model_len, dtype=str(cfg.dtype),
                full_attention_layers=full, linear_attention_layers=len(kinds) - full,
                kv_bytes_per_token=kv_bytes, frost_cutoff=qwen35_cutoff(path))


def main():
    from transformers import AutoTokenizer

    assert FrostDecodePath.run.__name__ == "counted_run"
    assert FlashInferCuteDSLSm90Experts.apply.__name__ == "counted_apply"
    assert jit_monitor._handle_jit_event.__name__ == "counted_jit_event"
    assert kernel_warmup.flashinfer_autotune.__name__ == "autotune_then_precompile"
    import vllm.utils.flashinfer as fi_utils

    out = dict(buckets=list(fi_utils.flashinfer_get_hybrid_num_tokens_buckets(2048)))
    try:
        out["qwen35_config"] = qwen35_model_config()
    except Exception as exc:  # reported, so the other checks still print
        out["qwen35_config"] = f"{type(exc).__name__}: {exc}"
    for model in MODELS:
        for arm in ARMS:
            options = engine_options(model, arm)
            AsyncEngineArgs(**options)
            KernelConfig(moe_backend=options["moe_backend"])
        if not Path(MODELS[model]["path"], "config.json").exists():
            out[model] = "not staged"
            continue
        tok = AutoTokenizer.from_pretrained(MODELS[model]["path"])
        plans = {f"{f}_c{c}": cell(f, c, 0, tok) for f, c in cells(model)}
        out[model] = dict(
            requests={k: len(v["requests"]) for k, v in plans.items()},
            prefill_tokens={k: sorted({len(r["tokens"]) for r in v["requests"]})
                            for k, v in plans.items() if k.startswith("prefill")},
            agree=len(agreement()["requests"]),
            smoke={f"{f}_c{c}": len(cell(f, c, 0, tok, smoke=True)["requests"])
                   for f, c in cells(model)},
        )
        if model == "qwen35":
            out[model]["frost_cutoff"] = qwen35_cutoff(MODELS[model]["path"])
        if MODELS[model]["gsm8k"]:
            g = gsm8k(tok, MODELS[model]["cutoff"])
            out[model]["gsm8k"] = dict(problems=len(g["requests"]), gold=g["requests"][0]["gold"],
                                       prompt_tail=g["requests"][0]["text"][-240:])
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
