# PhaseMoE implementation and performance investigation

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

```sh
python investigation/environment/collect.py --output investigation/environment/local.json
python approach_1_individual_kernel_fusion/verify_snapshot.py
```

Detailed experimental commands and reports are added as each phase is verified.
