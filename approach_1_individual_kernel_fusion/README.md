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

## Original measurements and interpretation

[results/olmoe-bf16-initial.json](results/olmoe-bf16-initial.json) is the original
60-case artifact, including raw samples, correctness, environment, and all four
backends (PyTorch, grouped, hybrid, uniformly fused). It was recovered unchanged
from Git, not regenerated during this restoration. The measured source revision
is the same `386b9ce` snapshot restored here.

For synthetic uniform routing, median CUDA-event **full expert-block** latency
was 60.003 ms grouped versus 65.762 ms uniformly fused at 8 tokens (about 9.6%
slower). At 512 tokens it was 96.593 ms versus 314.802 ms (3.26x slower).
These numbers include packing, allocation, gate/up, activation, down projection,
and combination, but exclude router selection, attention, normalization, and
checkpoint loading. They are not full-model latency.

The run used OLMoE dimensions (64 experts, top-8, H=2048, I=1024), random weights,
BF16 storage and FP32 accumulation, eager execution, 20 warmups and 100 samples.
Hardware was an RTX 4060 Laptop under WSL2, with PyTorch 2.9.0+cu128 and Triton 3.5.0.
The [historical power diagnostic](results/gpu-power-state.txt) reports P8,
210 MHz SM, 405 MHz memory, a 15 W limit, and active software power/thermal caps.
Clocks were not locked, backend order was fixed, and no Nsight memory counters
were collected. These exploratory results do not establish performance on the
target cluster GPUs or against production MoE implementations.

At H=2048, avoiding a BF16 projected row's write plus read saves 8 KiB per
assignment; an expert's I-by-H down-weight matrix is 4 MiB. The 8-token uniform
case has 26 singleton experts: 208 KiB of potentially avoided intermediate
traffic versus 104 MiB of their down-weight tensors. These are tensor-size
calculations, not measured DRAM transfers. Reduced weight reuse, scalar reduction
costs, and weaker Tensor Core use are hypotheses for the slowdown, not proven
causes. The experiment does not justify treating fusion as universally beneficial
or harmful, or prescribing a future threshold policy.

## Provenance and restoration validation

[source-manifest.json](source-manifest.json) records the original Git revision,
path and SHA-256 for all ten recovered source/config/test files and three evidence
files. The runner, this README, and verification tool are new additions. LF line
endings are enforced locally so recovered file hashes survive Windows checkouts.
Verify the snapshot without installing dependencies:

```sh
python approach_1_individual_kernel_fusion/verify_snapshot.py
```

During restoration, the original suite passed **125 tests** on the existing
Linux/WSL CUDA environment (PyTorch 2.9.0+cu128, Triton 3.5.0, RTX 4060 Laptop).
The runner also passed all **24 tiny BF16 GPU smoke cases** across grouped/fused
execution, empty/nonempty inputs and three routing distributions. These checks
verify correctness and wiring; their short timings are not new performance evidence.
The root baseline suite separately passed all **72 tests** after restoration.
