# Approach 1: individual down-projection fusion

This folder recovers the original brute-force experiment from commit
`386b9ce9bc902cd4dbbde7d5fe28eeaa535ae446`. It is a historical experiment,
not a completed optimization or a replacement for the root baseline.

The brute-force mode is `triton_fused`: every routed expert's down projection
is computed directly inside output combination, using chunked matrix-vector
reductions. One program owns a token/output tile and loops over its selected
experts. **It does not launch a separate kernel per expert, and it does not fuse
the entire expert MLP.** Gate/up projections and activation remain a shared
grouped stage.

All six original Python modules are preserved byte-for-byte, together with the
original project configuration. That includes the original `triton_grouped`
control, `triton_hybrid` comparison, PyTorch reference, synthetic routing, and
benchmark harness. Later tuning, alternate dispatch, pretrained integration,
and ablation implementations are not part of this initial experiment.

This is a standalone project with its own `src/phasemoe` package. Run it in a
separate process from the root baseline, with this folder's `src` first on
`PYTHONPATH`. Do not install both projects into the same environment: they have
the same historical distribution and import name. A separate virtual environment
is recommended. The root package does not import this experiment.

From this folder, using an environment with the root project's documented
PyTorch/Triton dependencies:

```sh
PYTHONPATH="$PWD/src" python -m phasemoe.benchmark \
  --preset tiny --device cpu --tokens 1 8 --backends torch \
  --warmup 1 --repetitions 3 --output runs/cpu-smoke.json
```

The historical reference predates the root baseline's autocast precision fix.
Keep ambient autocast disabled, as in the standalone CLI. Preserving this snapshot
does not incorporate later fixes or imply that the original strategy was optimal.

## Tests and reproduction

The original three test files are also preserved. They cover the reference,
routing, benchmark protocol, and GPU correctness for grouped, fused, and hybrid
modes, including empty inputs, tails, routing distributions and three dtypes.
CPU-only environments skip CUDA tests.

The Linux/WSL runner selects this folder's package explicitly and works from any
working directory. Set `PYTHON` to an absolute interpreter path if needed:

```sh
bash approach_1_individual_kernel_fusion/run.sh test
bash approach_1_individual_kernel_fusion/run.sh cpu-smoke
bash approach_1_individual_kernel_fusion/run.sh gpu-smoke
bash approach_1_individual_kernel_fusion/run.sh benchmark
```

`gpu-smoke` checks tiny BF16 grouped/fused workloads; it is not performance
evidence. `benchmark` runs OLMoE dimensions with 20 warmups and 100 samples,
comparing grouped with uniform fusion across five token counts and three routing
distributions. It validates each case before timing. Extra CLI arguments can
override these defaults. Generated JSON files stay in this folder's ignored
`runs/` directory. The historical benchmark uses a fixed backend order; reruns
are exploratory and need controlled clocks and stronger controls for new claims.

Root CI runs this project's CPU tests in a separate process with its own import
path, in addition to the unchanged baseline tests. Neither project requires
installing the other package.
