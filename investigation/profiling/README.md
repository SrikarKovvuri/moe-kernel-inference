# Profiling evidence and metric definitions

Nsight Systems and Nsight Compute were not installed in the checked Linux PATH
or Windows NVIDIA installation locations. No installation or privileged GPU
counter/clock setting was attempted. `environment/local.json` records tool
discovery. The available fallback is PyTorch Profiler with CPU+CUDA/CUPTI activity
and Triton compiler metadata/PTX, collected by `gpu_profile.py`.

`local-v2/profile.json` is the completed nine-capture run. `local/` preserves the
first trace and failed bookkeeping attempt; it is not included in comparisons.
Open `.trace.json` files in Perfetto or Chrome's tracing viewer. Plotting code
generates annotated timelines from the second warmed profiled call in each trace.
All traces contain three calls after twenty warmups, with resident tensors.

## Available metrics

- **Kernel durations (microseconds):** CUDA timeline event durations. Collected
  under profiler overhead; never substituted for ordinary event/wall benchmark
  samples. Grouped, heavy-down, gate/up and combine are identifiable by kernel name.
- **Kernel count (count/call):** actual CUDA kernel events divided by captured
  calls. Memory copies are separate events and not counted as kernels.
- **Interkernel gaps (microseconds):** next kernel start minus previous kernel
  end, clamped at zero on this serial stream. They may include host launch delay;
  they are not warp-stall measurements.
- **Stream activity fraction (%):** summed kernel durations divided by span from
  first kernel start to final kernel end. This is not SM occupancy or GPU FLOP
  utilization and is affected by profiler overhead and inter-call gaps.
- **Runtime/driver API names and counts:** CUDA API events reveal synchronization,
  allocation and copies. The explicit final synchronization and profiler shutdown
  must not be mistaken for data-dependent synchronization inside the kernel path.
- **Copy direction and size (bytes):** timeline memcpy events. Observed sort copies
  are DtoD, not a CPU route-count round trip. Source-level tensor allocation is
  distinct from a fresh `cudaMalloc`; the caching allocator reuses reservations.
- **Active/reserved/peak allocation (bytes):** PyTorch allocator counters,
  not physical memory traffic. Profile memory instrumentation affects the run.
- **Registers/thread and shared bytes/block:** loaded-kernel metadata from Triton.
  Compiler-reported spill counts are zero for the six collected variants.
- **Pipeline stages and warps:** compiler metadata; this environment defaults to
  three stages and the source requests four warps.
- **Theoretical warp occupancy (%):** `resource_limits.py` calls the CUDA driver
  `cuOccupancyMaxActiveBlocksPerMultiprocessor` on loaded kernels, using 128
  threads and the actual dynamic shared-memory requirement. Maximum blocks times
  threads divided by the device's maximum threads/SM gives a resource ceiling.
  It does not measure achieved active warps, eligible warps or grid utilization.
  Seven original/diagnostic kernels have PTX and TTGIR under `resource-limits/`.
  The [CUDA API reference](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__OCCUPANCY.html)
  defines this calculation. Cached compiler debug paths may name the old checkout;
  executed source hashes and bootstrap checks establish source identity.
- **PTX instruction patterns (static counts):** inspect matrix instructions,
  FP32 arithmetic, shuffle/barrier, local/shared/global memory and atomics. These
  counts are not executed instruction totals; loops, unrolling and compiler
  lowering affect dynamic work. PTX is virtual assembly, not final SASS.
- **Clock/power/temperature and device activity:** separate `nvidia-smi` CSV at
  roughly one-second intervals during ordinary timing. Actual timestamps are
  retained; missing/delayed samples are not filled. GPU activity is a coarse
  device metric, not achieved warp occupancy. WSL may not expose all processes.

## Not measured

No DRAM transaction bytes/bandwidth, L1/L2 hit rates, shared-bank conflicts, executed
FLOP/Tensor Core utilization, eligible warps, active-SM distribution, stall reasons,
or atomic contention hardware counters were collected. Do not infer them from
static PTX or the profiler's `est. achieved occupancy %` field. The memory plots
use explicitly labeled logical estimates and an empirical copy-rate reference.

Reference: [NVIDIA Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
describes how counter collection/replay and metric interpretation differ from
ordinary timing. Tool absence is an evidentiary limit, not evidence of zero traffic.
