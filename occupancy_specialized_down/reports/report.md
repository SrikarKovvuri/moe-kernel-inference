# Occupancy-specialized down projections — RTX 4060 Laptop

| M | Experts | Weight MiB | Grouped µs | Specialized µs | Speedup (trial range) | Graph winner |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 4 | 5.95 | 5.89 | 1.005× (1.000–1.011) | unclear |
| 1 | 8 | 32 | 28.38 | 28.32 | 1.002× (0.994–1.003) | unclear |
| 1 | 32 | 128 | 543.10 | 543.62 | 0.999× (0.998–0.999) | unclear |
| 1* | 64 | 256 | 1080.06 | 1081.09 | 0.999× (0.997–1.000) | unclear |
| 2 | 1 | 4 | 5.89 | 5.95 | 0.989× (0.989–0.989) | unclear |
| 2 | 8 | 32 | 28.42 | 28.48 | 0.998× (0.998–0.999) | unclear |
| 2* | 32 | 128 | 545.02 | 545.79 | 0.998× (0.996–0.999) | unclear |
| 2 | 64 | 256 | 1083.65 | 1083.90 | 1.000× (0.999–1.000) | unclear |
| 4 | 1 | 4 | 6.08 | 6.08 | 1.000× (0.995–1.011) | unclear |
| 4 | 8 | 32 | 30.69 | 30.78 | 0.994× (0.993–1.006) | unclear |
| 4* | 16 | 64 | 275.07 | 276.74 | 0.994× (0.987–0.999) | unclear |
| 4 | 32 | 128 | 546.69 | 546.82 | 0.999× (0.998–1.000) | unclear |
| 4 | 64 | 256 | 1086.98 | 1089.41 | 0.998× (0.997–0.998) | unclear |
| 8 | 1 | 4 | 6.34 | 6.40 | 0.990× (0.990–0.990) | unclear |
| 8* | 8 | 32 | 34.59 | 34.62 | 0.996× (0.971–1.009) | unclear |
| 8 | 32 | 128 | 551.81 | 552.32 | 0.999× (0.999–0.999) | unclear |
| 8 | 64 | 256 | 1094.40 | 1097.98 | 0.997× (0.996–0.997) | unclear |
| 16 | 1 | 4 | 6.78 | 6.98 | 0.972× (0.950–0.982) | unclear |
| 16* | 4 | 16 | 16.32 | 16.35 | 0.992× (0.984–1.014) | unclear |
| 16 | 8 | 32 | 44.06 | 45.86 | 0.961× (0.954–0.991) | unclear |
| 16 | 32 | 128 | 555.26 | 555.65 | 0.999× (0.999–0.999) | unclear |
| 16 | 64 | 256 | 1107.71 | 1110.66 | 0.997× (0.997–0.998) | unclear |
| 32 | 1 | 4 | 9.92 | 10.50 | 0.945× (0.927–0.966) | unclear |
| 32 | 8 | 32 | 73.15 | 78.66 | 0.877× (0.850–1.001) | unclear |
| 32 | 32 | 128 | 566.02 | 566.40 | 0.999× (0.995–1.000) | unclear |
| 32 | 64 | 256 | 1126.02 | 1139.07 | 0.988× (0.987–0.991) | unclear |
| 64 | 1 | 4 | 16.10 | 15.62 | 1.031× (1.024–1.034) | unclear |
| 64 | 8 | 32 | 131.81 | 125.73 | 1.059× (1.039–1.067) | unclear |
| 64 | 32 | 128 | 588.67 | 590.59 | 0.996× (0.993–0.997) | unclear |
| 64 | 64 | 256 | 1171.20 | 1179.14 | 0.993× (0.993–0.993) | unclear |

Latencies are **microseconds per call from CUDA Graph replay**, median of three
trial medians. Speedup is the median/range of **within-trial** ratios, so it need
not equal the ratio of the two displayed medians. “Grouped” is the fastest of the
unchanged historical kernel, tile-tuned historical kernel, general exact-schedule
grouped dot, and library bmm in that trial. The specialized candidate is the
**frozen tuning winner**: compile-time-M dot for all 30 shapes.

\* Fixed-work controls: 64 token–expert assignments and 268,435,456 useful FLOPs
each. Every expert has its own 4 MiB BF16 down matrix; the resident 64-expert pool
is always 256 MiB. Different rows have different distinct weight footprints.
Compare specialized versus grouped **within a row**, not different occupancies.

**Decision: no tested specialization qualifies.** The registered rule requires
≥1.05× in all three trials on graph-event timing, or on both eager event and
synchronized wall timing. Zero shapes passed either rule. “Unclear” means neither
direction establishes a repeatable ≥1.05× winner; the practical default remains
grouped GEMM. Even the closest candidate, M=64/E=8, ranges from 1.039× to 1.067×
despite its 1.059× median. The conditional mixed-workload dispatcher was therefore
**skipped**, not evaluated and found slow.

![Speedup versus tokens per expert, with three-trial ranges](speedup-vs-occupancy.png)

## What the experiment establishes

- **Improving the old baseline is not evidence for M specialization.** At M=1,
  E=8, fixed-M dot takes 28.32 µs versus historical 37.63 µs (1.329× paired
  speedup). The general prepared-schedule grouped kernel takes 28.38 µs, reducing
  that advantage to 1.002×. At M=1/2/4/8, E=8, both dot families selected
  BM/BN/BK=16/64/64, four warps, three stages. All winning parameters and static
  compiler resources are in [selected-configurations.csv](selected-configurations.csv).
- **The singleton SIMT GEMV improved but still lost.** At M=1/E=8, its tuned
  37.95 µs beats the adapted original GEMV's 55.23 µs, but not grouped dot's
  28.38 µs. The adapted control retains the historical arithmetic with TOP_K=1
  assignment mapping. The [legacy rerun](../raw_results/reproduction-legacy.json),
  performed first, separately retains the exact original TOP_K=8 mapping:
  its all-singleton GEMV took 1.02–1.87× the grouped time across trials.
  That large first-trial outlier is retained.
- **Sharing rows helps SIMT in some conditions, but does not close the gap.**
  At identical BN/BK=32/64, four warps and three stages, M=2/E=8 sharing two
  rows gives 1.358× (1.355–1.363×) over independent GEMVs. At M=4/E=8, two
  rows give 1.371× and four give 1.166×. More sharing is not automatically
  faster, and the benefit is not uniform across expert counts. In the separate
  fair family-tuned comparison, shared SIMT still takes 48.64 µs versus grouped
  28.42 µs at M=2/E=8, and 79.42 versus 30.69 µs at M=4/E=8.
  See [matched-row results](matched-row-reuse.csv) and
  [family comparisons](family-comparisons.csv).
- **Source-level interpretation:** general grouped dot already reuses expert
  weights across rows. Knowing M removes runtime masks/metadata work but does
  not create that reuse for the first time. SIMT uses FP32 multiplies/reductions;
  dot uses matrix multiplication. These are source observations, not measured
  cache, bandwidth or achieved-occupancy explanations. All 1,790 tuning attempts
  compiled, passed correctness and reported zero compiler spills.

## Method and limits

These are synthetic **down-only** BF16 [M,1024] × [1024,2048] microbenchmarks,
not full-model inference. Inputs, distinct expert weights, routes and preallocated
BF16 output storage are identical within each comparison; accumulation is FP32.
The independent FP32 per-expert oracle checks all elements at atol/rtol=0.005 and
relative L2≤0.005. All 708 confirmation candidate checks passed; maximum relative
L2 was 0.001690. Tail shapes, shuffled/noncontiguous IDs and output guards are tested.

The [plan](../PLAN.md) limits each family to 12 configurations, tunes on seed 101,
and freezes choices before seeds 0/11/22. Confirmation uses 20 warmups/100 randomized
paired eager rounds and 10 warmups/60 graph rounds. Graphs replay 16 calls for E≤8
and four otherwise. They measure warm repeated execution, not cold-cache latency.
Packing, classification, scheduling metadata, views, allocations, JIT and validation
are excluded. No fusion, weighted combine, concurrent streams or persistent scheduling.

Active experts occupy a randomized contiguous window of a 64-expert pool, with
shuffled specialized launch order. This permits the mature bmm control to use
the same storage without copying weights. Noncontiguous IDs are correctness-tested,
not performance-characterized here. Installed PyTorch 2.9's grouped API executes
locally but has no preallocated-output overload; optional grouped libraries were
absent. [Backend probe](../environment/backends.json). bmm is an equal-size batched
control, not a variable-size grouped backend.

RTX 4060 Laptop, WSL, PyTorch 2.9.0+cu128, Triton 3.5.0; no clock/power changes.
During primary confirmation, samples with utilization≥50% show SM clocks
1515–2610 MHz (median 1935), power 17.33–56.56 W (median 54.74), and
43.4–66.2°C. These whole-run samples include warmup/validation, not per-kernel
counters. The matched-row run was more variable: 315–2580 MHz and 9.64–59.38 W;
some E=8 absolute SIMT latencies varied over 4× while the paired sharing ratios
remained stable. No outliers were discarded or causal explanation established.
Full ranges and telemetry are retained in [decisions.json](decisions.json)
and [raw results](../raw_results/). Three input/order trials are not confidence
intervals or evidence about other GPUs, layouts or cold-cache/full-block behavior.

## Reproduce and audit

[Commands and file guide](../README.md); [full per-baseline ratios and latency
ranges](baseline-comparisons.csv); [raw confirmation](../raw_results/confirmation.json).
The local suite passes **31 tests**, Ruff passes, and the
[evidence audit](evidence-verification.json) checks **353,160 timing samples**,
frozen selections, recoverable measured source hashes and unchanged original
kernels/results. The baseline package imports none of these experimental kernels.

**On this RTX 4060 Laptop, keep tuned grouped GEMM for every tested M=1,2,4,8,16,32,64
and expert count. No tested specialization earns dispatch.** This is a boundary
for the measured candidates and conditions; different kernel designs, broader
fusion and scheduling remain open research directions.

