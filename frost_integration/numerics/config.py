"""Constants and plans for the Qwen3 numerics study. No vLLM imports, so the CPU tests
and the analysis can use them."""

MODEL = "/weights/qwen3"
LAYERS = 48
EXPERTS = 128
TOP_K = 8
HIDDEN = 2048
INTER = 768
# e2e1's greedy agreement outputs, as written by frost_integration.e2e.deploy.
E2E1 = "/out/e2e1/e2e/qwen3/accuracy"
PROMPT_ID = "agree-0"
PROMPT_TOKENS = 10
# First output token at which e2e1's arms differ, and the token each picked there.
SPLIT = 53
STOCK_TOKEN = 7046
FROST_TOKEN = 678
WATCH = (STOCK_TOKEN, FROST_TOKEN)
TOPK = 64
# Rows per [up | gate] block in the CuTe-DSL w13 that Frost reads in place.
GROUP = 32

ARMS = {"stock": "auto", "frost": "flashinfer_frost", "triton": "triton"}
EXPERTS_CLASS = {"stock": "FlashInferCuteDSLSm90Experts", "frost": "FlashInferFrostExperts",
                 "triton": "TritonExperts"}
EXTENSION = "frost_integration.numerics.extension.NumericsProbe"


def engine_options(arm, graphs=True, trace=False, memory=0.90):
    """e2e1's engine settings (frost_integration.e2e.deploy.engine_options) for one arm.

    Without graphs, torch.compile still runs but every step executes in Python, so the
    MoE wrapper can record and switch kernels per layer. Trace replay lets a request
    force its output tokens while the logits stay real.
    """
    options = dict(
        model=MODEL,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        max_model_len=2048,
        gpu_memory_utilization=memory,
        enable_prefix_caching=False,
        enforce_eager=False,
        seed=73,
        disable_log_stats=True,
        worker_extension_cls=EXTENSION,
        moe_backend=ARMS[arm],
    )
    if not graphs:
        options["compilation_config"] = {"cudagraph_mode": "NONE"}
    if trace:
        options["enable_trace_replay"] = True
    return options


def use_frost(plan, step, layer):
    """Whether a one-token MoE call at this decode step and layer runs Frost.

    An empty plan is production behavior. `frost=False` sends every one-token call to
    CuTe-DSL; `steps` and `layers` restrict Frost to those decode steps and layers.
    Step k is the forward that produces output token k.
    """
    if not plan.get("frost", True):
        return False
    steps, layers = plan.get("steps"), plan.get("layers")
    return (steps is None or step in steps) and (layers is None or layer in layers)


def expected_paths(plan, tokens, layers=LAYERS):
    """The kernel each MoE call should run for a request producing `tokens` output tokens:
    the prefill runs CuTe-DSL in every layer, then each one-token step follows the plan.
    As `[step, path, calls]` rows, the form the worker records."""
    rows = [[0, "cutedsl", layers]]
    for step in range(1, tokens):
        frost = sum(use_frost(plan, step, layer) for layer in range(layers))
        rows += [[step, p, n] for p, n in (("cutedsl", layers - frost), ("frost", frost)) if n]
    return sorted(rows)


# Teacher-forced variants on the stock token trajectory. Each records the logits at
# every step; the first two also record every layer's MoE inputs and outputs.
VARIANTS = {
    "cute": dict(frost=False),
    "frost": dict(),
    "frost_at_split": dict(steps=[SPLIT]),
    "frost_before_split": dict(steps=list(range(1, SPLIT))),
}
CAPTURED = ("cute", "frost")
HISTORY = (0, 1, 2, 4, 8, 16, 24, 32, 40, 44, 48, 50, 51, 52)


def sweeps(layers=LAYERS, history=HISTORY):
    """Runs that move Frost through the split step's layers and through the history.

    Each run forces the stock tokens up to the split and records only the split step.
    """
    runs = [(f"layer_{n}", dict(steps=[SPLIT], layers=[n])) for n in range(layers)]
    runs += [(f"layers_to_{n}", dict(steps=[SPLIT], layers=list(range(n + 1))))
             for n in range(layers)]
    for k in history:
        steps = list(range(1, k + 1))
        runs.append((f"history_{k}_cute", dict(steps=steps)))
        runs.append((f"history_{k}_frost", dict(steps=[*steps, SPLIT])))
    return runs
