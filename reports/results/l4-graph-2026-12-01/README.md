# L4 CUDA-graph timing and launch-overhead split, 2026-12-01

The same 18 benchmark cases as `../l4-2026-11-28/`, rerun on a second L4 with the
benchmark's `--graph` option, plus a per-call split of eager grouped latency into GPU
busy time and idle gaps between launches. Kernels, tiles and dispatch are unchanged:
CUDA-graph replay only removes Python launch work, as serving engines such as vLLM do.
It is not a kernel optimization, and this is not the L40S/A6000 target replication.

## Setup

- GPU: NVIDIA L4, compute capability 8.9, 58 SMs, 72 W power limit, driver 620.70.10.
- VM: `g2-standard-4` (4 vCPU Intel Xeon @ 2.20 GHz), `europe-west2-a`, created from a
  machine image of the 2026-11-28 VM (same Debian 13 disk, driver and Python environment)
  because no zone in North America had L4 capacity.
- Software: Python 3.13.5, PyTorch 2.9.0+cu128, Triton 3.5.0, CUDA runtime 12.8; one CPU thread.
- `overhead.json`: commit `a1661e1`, clean working tree,
  `python scripts/profile_overhead.py --tokens 1 8 128`, 2026-12-01 04:08 UTC.
- `baseline.json`: commit `e5087ec`, clean working tree, started 2026-12-01 04:14 UTC:
  `python -m phasemoe.benchmark --preset olmoe --device cuda --dtype bfloat16 --tokens 1 8 128
  --distributions uniform balanced skewed --backends torch triton_grouped --warmup 20
  --repetitions 100 --graph`.
- Protocol: BF16, OLMoE shape (E=64, top-8, H=2048, I=1024), seeds 0/1/2, 20 warmups and
  100 samples per case. Graph timing captures one grouped call after three side-stream
  warmups, then measures 20 warmup and 100 timed replays; replay output is compared
  bitwise with eager output.

## Files

Unmodified JSON copied from the VM; `overhead.json` was `runs/overhead/overhead.json` there.

- `baseline.json` (SHA-256 `852f410f87a04c834263bc2d10dcdf65de9999102351fe5d1be627b462d05297`):
  18 cases with eager timing, plus `graph_timing` for the 9 grouped cases.
- `overhead.json` (SHA-256 `395e4ac1af5a2227dd264b2035026385a2f6b4f827def240feb78a12acf2c89f`):
  uniform T=1/8/128 with eager and graph timing and per-call GPU activity from 20 profiled calls.

## Results

All 18 cases passed the FP32-reference check (atol 0.02, rtol 0.03); largest relative L2
error 0.42%, largest absolute error 0.0084. All 9 graph replays matched eager output bitwise.

CUDA-event medians in ms from `baseline.json`:

| Routing | T | Active experts | PyTorch | Grouped eager | Grouped graph | Graph wall | Graph speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform | 1 | 8 | 5.371 | 0.801 | 0.456 | 0.474 | 1.76x |
| uniform | 8 | 43 | 14.606 | 2.707 | 2.353 | 2.379 | 1.15x |
| uniform | 128 | 64 | 20.879 | 3.948 | 3.625 | 3.651 | 1.09x |
| balanced | 1 | 8 | 5.322 | 0.798 | 0.457 | 0.478 | 1.75x |
| balanced | 8 | 64 | 19.564 | 3.832 | 3.482 | 3.503 | 1.10x |
| balanced | 128 | 64 | 20.473 | 3.946 | 3.616 | 3.637 | 1.09x |
| skewed | 1 | 8 | 5.374 | 0.804 | 0.456 | 0.474 | 1.76x |
| skewed | 8 | 17 | 7.834 | 1.389 | 0.955 | 0.974 | 1.45x |
| skewed | 128 | 27 | 10.635 | 1.927 | 1.625 | 1.646 | 1.19x |

Per-call split for uniform routes from `overhead.json` (a separate run, so eager medians
differ slightly from the table above). Idle time is the eager median minus profiled GPU
busy time; it is derived, not measured directly.

| T | Active experts | Eager | Graph | GPU busy (Triton + dispatch) | GPU ops per call | Idle in eager |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 0.804 | 0.462 | 0.454 (0.423 + 0.031) | 22 | 0.350 |
| 8 | 43 | 2.809 | 2.359 | 2.349 (2.316 + 0.033) | 22 | 0.460 |
| 128 | 64 | 4.055 | 3.634 | 3.616 (3.554 + 0.062) | 22 | 0.438 |

Observations:

- Eager grouped medians reproduce the 2026-11-28 run within 1% in 8 of 9 cases on a
  different VM; skewed T=8 is 6.6% slower (1.389 vs 1.303 ms).
- Each eager call issues 22 GPU operations: 19 small PyTorch dispatch operations and the
  three Triton kernels. Dispatch does 0.03-0.06 ms of GPU work; about 0.35-0.46 ms per
  call is the GPU idle between launches.
- Graph replay removes most of that idle time. Graph medians are within 0.02 ms of GPU
  busy time, giving 1.75x at T=1, 1.10-1.45x at T=8 and 1.09-1.19x at T=128.
- A least-squares line over the 9 grouped cases (an estimate, not a model) gives
  0.39 ms + 0.055 ms per active expert eager and 0.025 ms + 0.055 ms per active expert
  as a graph. The unchanged slope corresponds to about 227 GB/s for the 12.58 MB of BF16
  weights per expert, consistent with weight reads dominating; no memory counters were collected.

## Limitations

- One run per artifact on one VM with fixed backend order; no independent repeats.
- Clocks were not locked. Before/after snapshots show P0, SM 1380-2040 MHz and memory
  6251 MHz; these are not a continuous trace.
- Graph replay reuses one captured block with fixed inputs, routes and allocations.
  A model would need one graph per token count and routing that stays on the GPU.
- Every call reuses the same weights. T=1 reads 100.7 MB against a 48 MB L2, so L2 reuse
  should be limited, but it is not excluded.
- Graph replay p10-p90 spread is about 16% of the median at T=1 and 11% for skewed T=8;
  the other grouped graph cases are within 1%.
- The PyTorch loop synchronizes with the host (data-dependent `torch.where`) and is timed
  eagerly only. Graph speedups compare grouped graph with grouped eager.
- No Nsight Systems trace: Nsight was not installed and the VM had no internet access.
- Inputs, weights and routes are synthetic; T counts are not decode or prefill.
  Router, attention, normalization and model loading are excluded.

## Reproducing on Google Cloud

The machine image already contained the driver, Triton build tools and Python environment.
The London VM had no Cloud NAT, so the branch was copied in as a `git bundle` with
`gcloud compute scp --tunnel-through-iap` and fast-forwarded before each run.
