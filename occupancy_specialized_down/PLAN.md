# Occupancy-specialized down projection: registered experiment plan

Scope: synthetic BF16 OLMoE down projections only, H=2048 and I=1024. M is rows
per expert, not inference batch size. All variants share packed hidden rows,
64 expert weight matrices, expert IDs/offsets and preallocated BF16 output. No
gate/up, weighted combine, multi-stream or persistent execution is introduced.
Original production kernels and investigation results remain immutable.

## Sequence and comparisons

1. Re-run the existing investigation's isolated ablation harness, including exact
   original TOP_K=8 GEMV controls, before introducing new kernels. Store the new
   run under this directory; do not overwrite prior results.
2. Inspect locally available mature backends. Probe PyTorch grouped_mm's actual
   architecture/layout/output support. Include cuBLAS-backed torch.bmm for
   homogeneous expert groups with the same storage/views, clearly distinguished
   from a variable-size grouped backend. No package installation is planned.
3. Compare the unchanged historical grouped kernel, a bounded tile-tuned version,
   and a general grouped tl.dot baseline with a precomputed exact tile schedule.
   The last baseline controls for removing historical scheduling inefficiencies;
   it does not know M at compile time.
4. Test compile-time-M dot kernels and grouped SIMT reductions, including one-row
   independent GEMVs and multiple rows sharing a loaded weight tile. All experts
   in a homogeneous bucket execute in one launch. No output atomics/split-K.
5. Tune on separate input/order seed 101, then freeze per-case choices before
   confirmation on seeds 0, 11, 22. Store every attempted configuration, failures,
   correctness metrics, raw times and selection rule. No retuning on confirmation.
6. Only build and evaluate a small mixed-workload dispatcher if a specialized
   candidate passes the repeatability rule below. Otherwise report no measured
   specialization boundary and stop without a dispatcher.

## Workload grid and precision

- M=1,2,4,8,16,32,64; active experts E=1,8,32,64.
- Additional fixed-work rows (M,E)=(1,64),(2,32),(4,16),(8,8),(16,4), deduplicated
  with the main grid. These have 64 assignments but differing distinct weight
  footprints, which must be reported. All weight matrices are expert-specific.
- Randomize the active contiguous subrange in a 64-expert pool and permute the
  specialized launch order. This lets the mature bmm control use identical weight
  storage through a view, without a hidden weight-copy advantage. Additional
  correctness checks use noncontiguous IDs. Prepare packed offsets and
  schedules before isolated timing. Weights are BF16 normal/sqrt(I), hidden rows
  BF16 normal; independent FP32 per-expert linear algebra supplies the oracle.
- Disable TF32 and BF16 reduced-precision reductions for the library control.
  Every kernel uses FP32 accumulation and BF16 output. Record any incompatible
  backend rather than silently changing layouts/precision or allocating output.
- Test zero/inactive experts, shuffled IDs, tail dimensions, varied inputs and
  output-poison/guard correctness in addition to full-shape timed cases.

## Bounded tuning budget

At most 12 explicit configurations per family per workload: historical grouped,
exact-schedule grouped dot, compile-time-M dot, independent SIMT GEMV, and shared-row
SIMT. Families share their dot configuration list where applicable. The executable
catalog is recorded before tuning and is the authoritative list. Unsupported
configurations count as attempts and are reported. No unbounded autotuner.

Select the lowest median CUDA Graph event time on the tuning seed. Graphs replay
16 identical calls for <=8 active experts and four otherwise, with per-call
normalization and raw replay data retained. This resolution choice was made
before new-kernel timing and is shared by all variants within a row.
Each tuning candidate gets 10 warmups and 20 randomized rounds. Confirmation uses
20 warmups/100 randomized eager rounds plus 10 warmups/60 graph rounds, three
independent route/hidden/order trials. Kernels remain resident; generation,
metadata construction, compilation and validation are outside isolated timing.

## Decision rule, registered before new-kernel results

Report within-row ratios against historical grouped, tuned grouped controls,
and the available mature library control separately. The conservative comparator
is the fastest measured grouped/library baseline in each trial and mode.

A repeatable isolated kernel win requires graph-event speedup >=1.05 in all
three confirmation trials. A repeatable eager win requires >=1.05 on both event
and synchronized wall clocks in all three trials. Passing either is sufficient
to trigger a small dispatch experiment, with its mode stated; it does not imply
an eager or end-to-end win in the other mode. Smaller/mixed-sign differences are
reported as inconclusive. Trial ranges are descriptive, not confidence intervals.

If triggered, measure all launches for a tuned grouped baseline, precomputed
buckets, and bucket construction plus dispatch, on identical packed data and
outputs. Include no-qualifying and representative existing mixed/real routes.
Clearly separate kernel advantage, split-launch cost and classification cost.

## Deliverables

Separate reproducible scripts/tests/raw JSON and clock/power telemetry; a short
report led by a table of M, active experts, distinct weight bytes, grouped and
best-specialized latency (microseconds), speedup and winner; one speedup-versus-M
plot. Finish with a measured, mode-qualified specialization boundary or a clear
finding that no specialization is supported. Preserve meaningful Git checkpoints.
