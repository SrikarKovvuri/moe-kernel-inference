# PhaseMoE implementation and performance investigation

Start with the [final investigation report](reports/investigation.md), the
[implementation audit](audit/implementation.md), and the
[requirement completion audit](reports/completion-audit.md).

The current selective implementation has no repeatable material full-block win
across the controlled three-trial sweep. Same-GEMV fusion can help a little, but
matrix execution, the general combine path, and shared upstream work limit it.
The report distinguishes these findings from unmeasured cache/DRAM explanations.
The scale-4 correctness failure is preserved; standard-scale performance inputs
were independently checked. This is an investigation, not a new optimization.

This investigation audits the original `approach_1_individual_kernel_fusion`
snapshot without changing it. The supplied proposal targets A100; the user
explicitly approved the available RTX 4060 Laptop for this investigation.
No bucketed, persistent, or new production optimization is being implemented.

## Plan and evidence boundaries

1. Audit source, historical evidence and proposal compliance before experiments.
2. Establish an independent numerical oracle and controlled routing workloads.
3. Reproduce the historical eager protocol; then use randomized paired comparisons.
4. Characterize occupancy, stages, launches and compiler-generated instructions.
5. Run minimal diagnostic variants to separate GEMV, fusion, metadata and scheduling.
6. Produce analytical models, labeled plots, and an evidence-backed final report.

The original source and raw data remain immutable. `diagnostic_kernels.py`, when
used, is diagnostic only. Every run records source hashes, Git state, commands,
hardware, timing scope, and raw samples. New output paths must not already exist.
Smoke runs, profiler traces and ordinary timing samples are separate artifacts.

Directories: `audit/` source inventory and proposal mapping; `environment/` hardware
and tools; `inputs/` preserved real traces; `raw_results/` experiment JSON;
`profiling/` timelines/compiler output and tool availability; `plots/` standalone
figures; `reports/` synthesis. `experiment-log.md` records executed work.

All measurements concern an expert block with routing assignments supplied unless
explicitly labeled otherwise. Router, attention and normalization are not silently
included. Prefill/decode-like synthetic token counts are not actual generation.

## Environment

Use the existing Linux/WSL environment from the root runbook. No system package
installation, GPU clock changes or paid compute is needed. Scripts select the
historical package explicitly; they do not require installing it over the root
package. Start from the repository root:

Exact package versions are pinned in
[requirements/validation-linux.txt](../requirements/validation-linux.txt).
The existing environment used here is `/home/skovvuri/phasemoe-venv/bin/python`.
CPU checks need PyTorch/pytest; GPU scripts need Linux CUDA PyTorch/Triton;
analysis needs NumPy/matplotlib. No full checkpoint download is needed.

## Check preserved code and infrastructure

```sh
python approach_1_individual_kernel_fusion/verify_snapshot.py
python -m ruff check investigation
python -m pytest -q -c investigation/pyproject.toml investigation/tests
python -m pytest -q
PYTHON="$(command -v python)" bash approach_1_individual_kernel_fusion/run.sh test
```

The investigation, root and historical tests run in separate package contexts.
Observed local results: 41 / 72 / 125 passing tests. CPU CI skips CUDA tests.
The independent scaled-input experiment below is separate and intentionally
retains a numerical failure; those passing test counts do not erase it.

## Reproduce GPU evidence in fresh paths

From the repository root in Linux/WSL, use the activated validated environment.
These experiments are sequential; do not run competing GPU jobs at the same time.
New runs may vary with power, temperatures, driver and cache state.

```sh
RUN="runs/investigation-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
export PHASEMOE_INVESTIGATION_ENVIRONMENT="$RUN/environment.json"
python investigation/environment/collect.py --output "$RUN/environment.json"
python investigation/correctness.py --output "$RUN/correctness-full.json"
```

The last command is expected to exit nonzero for the documented scale-4 case on
this stack. Inspect the recorded failure; do not suppress an unexpected failure,
relax tolerance, or relabel the file complete. Diagnose it with:

```sh
python investigation/numerical_diagnostic.py --output "$RUN/numerical-stress-diagnostic.json"
```

The standard-scale benchmark harness independently validates each timed workload
before proceeding. Continue its separate investigation with:

```sh
python investigation/reproduce.py --output "$RUN/reproduction-original.json"
python investigation/benchmarks.py full --output "$RUN/controlled-full.json"
python investigation/benchmarks.py stages --output "$RUN/controlled-stages.json"
python investigation/run_remaining.py --output-dir "$RUN" --cache-dir "$RUN/triton-cache"
python investigation/gpu_profile.py --output "$RUN/profile/profile.json"
python investigation/resource_limits.py --output "$RUN/resources/resources.json"
```

`run_remaining.py` executes ablations, sensitivity, fixed-input graph controls,
empirical calibration and the fresh-Triton-cache first-call experiment. Each
ordinary comparison uses 20 warmups/100 samples and three seeds by default;
graph controls use 10 warmups/40 replays of four calls. `--from-step` resumes at
a later phase only when its output files do not exist. Keep partial/failed files
and select fresh paths for reruns. A `--limit` benchmark is explicitly a smoke run,
not a completed workload study.

Original production entrypoints are imported from the historical directory by
`bootstrap.py`. Diagnostics do not install over or modify the root baseline.
The optional environment variable associates new records with their newly
collected environment; archived measurements still point to the preserved local
environment record. Each record also contains current GPU/package/Git information.

## Rebuild analysis

Using the archived raw measurements:

```sh
python investigation/summarize.py
python investigation/report_facts.py
python investigation/verify_evidence.py
```

The first two commands regenerate derived figures/CSV/JSON, not raw measurements.
`verify_evidence.py` validates the checked-in investigation and its Git history;
use a full clone/history rather than a shallow clone for source recovery checks.
It verifies the known failed numerical case as a preserved finding, not as a pass.

For a fresh run, generate separate derived outputs:

```sh
python investigation/summarize.py --results-dir "$RUN" --profile "$RUN/profile/profile.json" \
  --reports-dir "$RUN/reports" --output "$RUN/plots"
python investigation/report_facts.py --results-dir "$RUN" --output "$RUN/reports/measurement-summary.json"
```

All 13 figures are provided as PNG and PDF. Plots label full-block versus isolated
timing, units, seeds and experimental conditions. Traffic/roofline figures use
logical estimates and measured reference rates; they are not DRAM-counter plots.
The comprehensive report is a reviewed synthesis, not automatically regenerated prose.

## Profiler scope and source provenance

[Profiling definitions](profiling/README.md) describe the nine CUDA traces, PTX,
TTGIR, theoretical resource ceilings, and missing hardware counters. Open
`.trace.json` in Perfetto or a Chrome tracing viewer. The original failed
bookkeeping attempt under `profiling/local` remains separate from `local-v2`.
No profiler installation or privileged counter setting is required by these scripts.

The raw records store invocation HEAD plus LF-normalized source hashes because
diagnostic edits were measured before committing. The
[verification manifest](reports/evidence-verification.json) maps executed
dependencies to exact recoverable commits. It does not pretend every unrelated
draft script hashed in a whole-tree snapshot was executed. Historical source and
route-input SHA-256 manifests are checked separately.

Every experiment family, command, failure and conclusion is recorded in the
[experiment log](experiment-log.md). See the [completion audit](reports/completion-audit.md)
for the boundary between finished investigation work and unresolved research.
