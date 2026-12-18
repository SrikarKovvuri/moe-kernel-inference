# Baseline midpoint evidence

This directory contains baseline measurements and a conservative midpoint report.
It does not contain an implemented research optimization or a performance verdict on one.

- `midpoint-report.md`, `.docx`, `.pdf`: concise report for team review.
- `results/baseline-initial.json`: 30 retained historical PyTorch/grouped-baseline
  cases, with unchanged raw timing samples and correctness metrics. The derivation
  records the original artifact hash, Git commit and removed unused metadata.
  These measurements describe the historical grouped path, not a fresh run of the
  simplified source. The full original artifact remains in Git history.
- `results/baseline-current.json`: fresh 18-case check of the simplified source,
  T=1/8/128, uniform/balanced/skewed, PyTorch/grouped, BF16, 20 warmups, 100 samples.
- `results/baseline-profile.json` and `baseline-trace.json`: fresh grouped-only
  stage measurements and one warmed diagnostic profiler trace at T=8, uniform.
- `results/source-audit.json`: verified measured benchmark/kernel hashes plus
  LF-normalized hashes for Git checkouts; raw measurement metadata is unchanged.
- `results/gpu-power-state.txt`, `cpu-hardware.txt`: original development hardware
  diagnostics. Fresh runs include their own per-case telemetry.
- `figures/`: current baseline latency and synthetic expert occupancy plots.
- `results/l4-2026-11-28/`: the same 18 cases and stage profile rerun on an NVIDIA L4
  in Google Cloud from clean commit `f550cf0`, with its own figures and README.
- `results/l4-graph-2026-12-01/`: the 18 cases on a second L4 with grouped CUDA-graph
  timing, plus a split of eager latency into GPU busy time and idle launch gaps.
- `h100-moe-gemm-feasibility.md`: a literature and source review (no new measurements)
  of whether an independent H100 BF16 expert-GEMM optimization is worth pursuing,
  based on main at `6bc3bc4`, upstream vLLM and FlashInfer, and published work.
- `frost-vllm-integration.md`: findings and implementation guide for an opt-in vLLM
  backend that runs FlashInfer Frost for small H100 decode batches and the SM90 CuTe
  DSL MoE otherwise, from one shared weight copy, with end-to-end results on OLMoE,
  Qwen3-30B-A3B and Qwen3.5-35B-A3B. Built on vLLM `349acd67` and FlashInfer 0.7.6.post1.

The report uses the fresh run. Both laptop sets are preliminary laptop/WSL measurements,
not target-cluster, actual decode, pretrained quality or production-performance claims.
Wall and CUDA-event clocks are retained separately. Bands show p10-p90 timing
samples, not confidence intervals from independent workload trials.

Measurements were collected while the source restructure was uncommitted. Metadata
preserves `git_dirty=true`, the parent revision and actual source-file SHA256 hashes.
The source audit verifies the measured benchmark/kernel modules and accounts for
Git's CRLF-to-LF normalization; plot labels were corrected afterward. Do not cite the parent revision alone as the
source for these new results or rewrite the original dirty-tree flag.
The matching measured source is in [checkpoint 5636091](https://github.com/SrikarKovvuri/moe-kernel-inference/tree/5636091e76d034196af7bd43fa8320638cf5d85a).
Later baseline fixes do not retroactively rerun or replace these measurements.

## Regenerate

```sh
python -m phasemoe.plots reports/results/baseline-current.json --output reports/figures
python scripts/build_midpoint_report.py --benchmark reports/results/baseline-current.json \
  --profile reports/results/baseline-profile.json --output reports
```

The report builder needs the `report` extra. Render and visually inspect the Word
report before exporting its PDF. Team UNIs, roles, dashboard-link acceptance and
team-size approval remain required before submission.
