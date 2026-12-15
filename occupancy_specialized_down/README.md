# Occupancy-specialized down projections

Independent experiment on the local RTX 4060 Laptop. This directory preserves the
original midpoint, historical fusion kernels and investigation results. It tests
only packed BF16 `[M,1024] @ [1024,2048]` expert down projections. M is the number
of assignments to **one expert**, not the inference batch size.

**Result: keep grouped GEMM for every tested occupancy.** None of the 30 shapes
passed the registered repeatability threshold against the strongest baseline.
See the [short report, table and plot](reports/report.md).

The [request](request.md), [registered plan](PLAN.md) and bounded
[configuration catalog](tuning-catalog.json) define the experiment. Tuning choices
were committed before confirmation. The original midpoint and historical kernels
are unchanged; these experimental kernels are not imported by the root package.

## Reproduce

Use the repository's [validated Linux/WSL environment](../requirements/validation-linux.txt).
Run from the repository root on a CUDA GPU; run one GPU experiment at a time.
Each measurement command refuses to overwrite an existing result. Use a fresh
output directory for a new run, and pass that run's tuning file to confirmation.

```sh
python -m pytest -q -c occupancy_specialized_down/pyproject.toml occupancy_specialized_down/tests
python -m ruff check occupancy_specialized_down
python occupancy_specialized_down/probe_backends.py --output runs/down/backends.json
python investigation/benchmarks.py ablations --output runs/down/reproduction-legacy.json
python occupancy_specialized_down/run_experiment.py tune --output runs/down/tuning.json
python occupancy_specialized_down/run_experiment.py confirm --tuning runs/down/tuning.json --output runs/down/confirmation.json
python occupancy_specialized_down/row_reuse.py --output runs/down/row-reuse.json
python occupancy_specialized_down/summarize.py --tuning runs/down/tuning.json --confirmation runs/down/confirmation.json --row-reuse runs/down/row-reuse.json --output-dir runs/down/reports
```

Or run `bash occupancy_specialized_down/reproduce.sh runs/new-down-run` for the
whole isolated experiment, including environment capture and correctness. The
output directory must be new. `PYTHON=/path/to/python` selects a virtual environment.
The matched-row diagnostic holds BN/BK/warps/stages fixed and does not affect the
registered specialization decision. `verify_results.py` audits the checked-in
evidence and Git provenance without running GPU benchmarks.

CPU-only CI runs the data-layout/oracle tests and skips CUDA kernel tests. GPU
tests cover every kernel family, full dimensions, masked dimension tails, empty
experts, noncontiguous IDs, output poisoning/guards and repeated output equality.
Every timed candidate is also checked against independent FP32 expert matmuls.

## Controls and scope

- `historical`: unchanged original grouped kernel and tile configuration.
- `historical_tuned`: same kernel, up to 12 tile/warp/stage configurations.
- `scheduled_dot`: general grouped dot with an exact prepared tile schedule;
  M is **not** known at compile time. This controls for old scheduling overhead.
- `library_bmm`: mature cuBLAS-backed PyTorch batched control for equal-sized,
  contiguous expert groups. It uses views of the identical weights/activations
  and preallocated output. It is not a variable-size grouped backend.
- `original_gemv_top1`: previous down-only GEMV arithmetic with TOP_K=1 mapping.
  The separate legacy reproduction retains the exact original TOP_K=8 mapping.
- `fixed_dot`, `independent_simt`, `shared_simt`: compile-time-M candidates;
  independent SIMT processes one row per program, shared SIMT processes 2/4/8
  rows using the same loaded expert weight tile.

The [local backend probe](environment/backends.json) found that PyTorch 2.9's
`_grouped_mm` executes on this GPU, but exposes no preallocated-output overload.
It is excluded from the primary equal-storage comparison for that reason.
Other optional grouped libraries were not installed. No packages were installed
for this experiment. Packing, classification, views, metadata, compilation,
validation and allocation are outside isolated timing. All experts in a bucket
execute in one Triton launch; there is no fusion, combine, stream splitting or
persistent scheduling.

## Evidence

- [Local environment](environment/local.json), [backend probe](environment/backends.json).
- [Raw measurements and telemetry](raw_results/): legacy reproduction, smoke,
  1,790 bounded tuning measurements, 90 confirmation rows and 24 matched-row trials.
- [Per-baseline comparisons](reports/baseline-comparisons.csv),
  [per-family comparisons](reports/family-comparisons.csv),
  [matched row-sharing comparisons](reports/matched-row-reuse.csv), and
  [frozen configurations/compiler resources](reports/selected-configurations.csv).
- [Decision](reports/decisions.json) and [evidence audit](reports/evidence-verification.json).
- [Experiment log](EXPERIMENT_LOG.md). Timing JSON retains samples, trial order,
  correctness, compiler resources, source hashes and Git state.

Graphs replay 16 calls for E<=8 and four otherwise. Per-call and unscaled samples
are both retained. They are a separate warm repeated-call control, not estimates
of cold-cache latency or complete model inference.

The conditional dispatcher was skipped because no isolated candidate qualified.
The reproducibility runner also stops at the isolated decision; a future run that
finds qualifying pairs still needs a mixed-workload experiment before deployment.
