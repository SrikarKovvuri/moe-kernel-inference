# Experiment log

## 2026-12-11: controls and harness

- Preserved the previous investigation and original source unchanged.
- Reproduced the existing eight-workload ablation suite on three seeds before
  measuring new kernels: `raw_results/reproduction-legacy.json` (24 rows).
- Probed the installed backends rather than assuming architecture support.
  PyTorch `_grouped_mm` works, but has no `out=` overload. The homogeneous primary
  comparison includes `torch.bmm(..., out=...)` with shared storage views.
- Recorded the bounded catalog and selection/repeatability rules in `PLAN.md`.
- Seven smoke workloads, M=1..64 and E=8, passed independent correctness.
  These only exercise the first configuration per family; they are not tuning or
  confirmation evidence.
- Validation: Ruff passed; 26 tests passed on the local GPU in 13.06 s.
  PyTorch emits a deprecation warning about the existing TF32 precision API.

The initial evidence records the previous Git HEAD plus dirty-tree status and
exact source hashes. The first experiment commit preserves those source versions.
