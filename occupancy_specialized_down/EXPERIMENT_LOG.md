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

## Analysis and matched-row diagnostic (before confirmation)

The primary decision rule is unchanged. Five CPU tests check that a faster library
baseline, one bad seed, missing wall-clock gains or duplicated seeds prevent a
false repeatability claim. The analysis validates the frozen measured source and
configuration choices before producing a decision.

An additional diagnostic will compare RM=1,2 (M=2) and RM=1,2,4 (M=4), for
E=1,8,32,64, at the **same** BN=32, BK=64, four warps, three stages. These variants
already belong to the declared tuning catalog. This holds every tile parameter
except the number of shared rows fixed; comparing independently tuned family
winners alone cannot attribute a difference to row sharing. It uses seeds
0,11,22 and the same eager/graph repetitions. It does not choose configurations,
change the primary decision, or add an optimization family.

## Bounded tuning frozen

The full seed-101 run completed all 30 shapes and 1,790 attempted candidate/control
measurements. Its complete per-family choices and best specialized family are
stored in `raw_results/tuning.json`. The best specialized family was `fixed_dot`
for every shape. The source, catalog and choices are checkpointed before running
the three confirmation seeds. No candidate is selected using confirmation data.

## Confirmation complete

All 90 workload/trial rows completed with correctness and repeated-output checks.
The frozen candidate did not pass the registered >=1.05x rule for **any** of the
30 shapes, on either graph-event timing or both eager clocks. Consequently the
conditional mixed-workload dispatcher is not implemented. The three input/order
trials are descriptive repeatability evidence, not confidence intervals or proof
that other specialized algorithms cannot win.

`reports/decisions.json` and the generated CSV files retain comparisons against
each baseline as well as the conservative fastest-baseline control. The matched
SIMT diagnostic follows without changing this primary selection or decision.

After all GPU measurements finished, the reproducibility runner gained an
environment-record override so a new run points to its freshly captured host
environment. This changes provenance metadata only. The two primary timing
artifacts still record identical measured harness/kernel hashes, preserved in
the earlier checkpoints; no kernels or timing loops were changed.

## Matched row sharing and final validation

All 24 matched-row workload/trial rows passed. With BN/BK=32/64 held fixed,
M=2/E=8 gains 1.358x by sharing two rows; M=4/E=8 gains 1.371x for two rows and
1.166x for four. Absolute latencies and clocks vary substantially, so the report
uses paired within-trial comparisons and preserves every sample/outlier. These
SIMT improvements do not change the primary no-specialization decision.

Final local validation: 31 tests passed in 7.26 s; Ruff passed. The evidence
verifier checked 353,160 timing scalar samples, frozen tuning choices and every
source hash in the five timing artifacts against Git history. Original source
and results remain unchanged. The one scientific plot was visually inspected.
