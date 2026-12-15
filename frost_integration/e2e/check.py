"""Pre-flight without a GPU: the worker extension wraps the pinned vLLM's MoE paths, both
arms' engine arguments parse, and every request plan builds from the staged weights."""

import json

from vllm.config import KernelConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe import (
    FlashInferCuteDSLSm90Experts,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_frost_moe import FrostDecodePath

from . import extension, reduce, run  # noqa: F401  (importing extension installs the wrappers)
from .deploy import engine_options
from .workload import ARMS, MODELS, TIMED, agreement, cell, gsm8k


def main():
    from transformers import AutoTokenizer

    assert FrostDecodePath.run.__name__ == "counted_run"
    assert FlashInferCuteDSLSm90Experts.apply.__name__ == "counted_apply"
    out = {}
    for model in MODELS:
        for arm in ARMS:
            options = engine_options(model, arm)
            AsyncEngineArgs(**options)
            KernelConfig(moe_backend=options["moe_backend"])
        tok = AutoTokenizer.from_pretrained(MODELS[model]["path"])
        plans = {f"{f}_c{c}": cell(f, c, 0, tok) for f, c in TIMED}
        out[model] = dict(
            requests={k: len(v["requests"]) for k, v in plans.items()},
            prefill_tokens={k: sorted({len(r["tokens"]) for r in v["requests"]})
                            for k, v in plans.items() if k.startswith("prefill")},
            agree=len(agreement()["requests"]),
            smoke={f"{f}_c{c}": len(cell(f, c, 0, tok, smoke=True)["requests"]) for f, c in TIMED},
        )
        if MODELS[model]["gsm8k"]:
            g = gsm8k(tok, MODELS[model]["cutoff"])
            out[model]["gsm8k"] = dict(problems=len(g["requests"]), gold=g["requests"][0]["gold"],
                                       prompt_tail=g["requests"][0]["text"][-240:])
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
