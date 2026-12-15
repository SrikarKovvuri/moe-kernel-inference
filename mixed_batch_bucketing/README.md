# Does bucketing a mixed MoE batch pay?

One batch is one OLMoE BF16 down projection over every routed assignment.
All three versions use the existing general Triton grouped GEMM
[`_scheduled_dot`](../occupancy_specialized_down/kernels.py). A uses one launch.
B launches each nonempty exact-count bucket with A's configuration. C uses B's
launch sequence with a configuration selected for its (tokens per expert, experts)
pair. The primary comparison is whole-batch A/C.

**One grouped launch won on every mixed workload.** C took longer than A on both
clocks in all 24 mixed workload/trial comparisons, even with precomputed buckets.
The [report](results/report.md) contains the nine-workload table, split costs and
per-bucket tuning gains. The [frozen choices](frozen.json) were pushed before the
three evaluation trials.

## Protocol recorded before measurement

- Use the local RTX 4060 Laptop, I=1024, H=2048, 64 independent BF16 weight
  matrices, FP32 accumulation, one stream and a preallocated BF16 destination.
- Construct feasible top-8 routes for three synthetic workloads. The requested
  batch has 16×1, 8×2, 4×4 and 2×8 assignments (experts × rows). The wider
  batch has 16×1, 8×2, 4×4, 6×8, 6×16 and 2×32, giving 256 assignments across
  32 tokens. The homogeneous control has 32×2, giving 64 assignments. Replay
  all six checked-in first-layer prefill routes with their original token/slot IDs.
  Store every count, including zeros, and every count histogram.
- Pack the original assignment activations once in stable expert-ID order.
  A, B and C use identical input, expert weights and output addresses. For all
  three, schedule experts by increasing positive count and then ID. With A's tile,
  concatenating B's schedules must reproduce A's entire schedule, row for row.
  Bucket-only metadata consists of tiny arrays of tile descriptors. There is
  zero bucket-only activation, weight or output copying. Validate the unpacked
  output against independent FP32 matmuls in original token/slot order.
- Use exactly the previous 12 grouped dot configurations for both A and C.
  Retest all candidates on the actual mixed batches and actual bucket sizes.
  Compare prior exact-shape winners where available. Give A a separate winner
  for each of the nine workloads. C uses one table keyed by (M,E) across workloads.
- Tune on input/order seeds 101 and 202. Precompile and validate all 12 configs.
  In each of 24 randomized rounds, run all 12 A configs and 12 complete bucket
  sweeps. Each bucket sees each candidate once per round. Randomize choices
  across bucket positions to sample mixed neighbors. A common untimed full-batch
  pass precedes each sample. Use precreated same-stream CUDA events at the
  boundaries during tuning to score each actual bucket in context. Only the
  training run has internal markers. Reuse A's measurements for its single
  identical homogeneous bucket. Choose the lowest median score across training
  appearances, normalizing each appearance's candidate medians to its fastest.
  Use catalog order to break exact ties. Freeze and commit the table before evaluation.
- Evaluate on seeds 0, 11 and 22 with fixed route IDs, shared weights and fresh
  activations/order each trial. Run 25 warmups and 120 randomly ordered paired
  rounds per batch. The existing eager timing harness records start before the
  first kernel and end after the last, synchronizes the end event, and records
  GPU-event and host wall times for the same call. Metadata, validation, JIT,
  route packing and output restoration are outside all measured calls.
- Run the homogeneous control on all three seeds first. Inspect a >1.05×
  A/B discrepancy in either direction on either clock before interpreting mixed
  batches. The control uses the same callable, launch arguments, configuration
  and schedule pointer for identical versions.
- Report median trial latencies in microseconds, three-trial ranges of A/C,
  signed A−C savings, A/B and B/C. A practical win requires A/C ≥1.05 on both
  clocks in every trial. Report mode-specific differences and positive subthreshold
  margins separately. A winning batch's wall-time saving is its hypothetical
  budget for constructing buckets. Eager replay measures actual serial dispatch.
  Record the laptop's clocks, power and temperature throughout.

The original kernels, historical raw runs and prior protocol are read-only inputs
to this experiment.

## Reproduce

From the repository root, use the [validated Linux/WSL environment](../requirements/validation-linux.txt).
Choose fresh output paths. The training and evaluation commands refuse to overwrite
existing runs. Each retains the source fingerprints, workload descriptions, raw
events, timing order, correctness, clock/power samples and software environment.

```sh
python -m pytest -q -c mixed_batch_bucketing/pyproject.toml mixed_batch_bucketing/tests
python mixed_batch_bucketing/tune.py --output runs/mixed/training.json --freeze runs/mixed/frozen.json
python mixed_batch_bucketing/evaluate.py --training runs/mixed/training.json --frozen runs/mixed/frozen.json --output runs/mixed/evaluation.json
python mixed_batch_bucketing/report.py --training runs/mixed/training.json --frozen runs/mixed/frozen.json --evaluation runs/mixed/evaluation.json --output-dir runs/mixed/results
```

After the A/B/C timings, a separate preparation measurement times construction and
upload of the selected tile descriptors for each arm. A one-call PyTorch/CUPTI
timeline checks actual grouped-kernel counts, stream IDs and device copies outside
the latency measurements.

To verify the checked-in measurements and regenerate the report on CPU, run the
following from the repository root. Only the Python standard library is needed.

```sh
python mixed_batch_bucketing/report.py --training mixed_batch_bucketing/raw/training.json --frozen mixed_batch_bucketing/frozen.json --evaluation mixed_batch_bucketing/raw/evaluation.json --output-dir mixed_batch_bucketing/results
```
