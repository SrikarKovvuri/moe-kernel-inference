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
