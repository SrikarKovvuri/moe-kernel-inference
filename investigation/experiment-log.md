# Investigation log

## 2026-12-11: source and environment audit

- Starting revision: `2c4c6a4184f9c5fea39a1262e16667febe6c07bb`; clean tree,
  up to date with `origin/main` after fetch.
- Read the supplied audit request, all historical kernel/reference/routing/
  benchmark modules and tests, root baseline implementation and profiling,
  run scripts, environment configuration and previous reports.
- Local GPU approved explicitly by the user. WSL reports RTX 4060 Laptop,
  compute capability 8.9, 24 SMs, about 8 GiB memory, 32 MiB L2;
  PyTorch 2.9.0+cu128 and Triton 3.5.0.
- `command -v ncu`, `command -v nsys`, Windows `Get-Command`, and checked NVIDIA
  installation directories found no Nsight installation. No system dependencies
  installed. PyTorch CUDA profiler and Triton compiler artifacts are the fallback.
- Historical six first-layer prefill route traces exist at `905a50c`; they can
  be replayed without a checkpoint download. They do not cover later layers or decode.
- Static findings, awaiting experimental validation: threshold bypass exists;
  hybrid still allocates full projected rows; no atomics in output combination;
  main compute launches are grouped=3, hybrid=3, uniform fusion=2, plus shared
  metadata work. Do not confuse launch grids with actual nonempty expert tiles.

## Independent numerical checks and a preserved failure

- `python -m pytest -q -c investigation/pyproject.toml investigation/tests`: 40
  infrastructure tests passed. An import-order issue introduced by import sorting
  was fixed before committing the numerical harness; no kernel code changed.
- `python investigation/correctness.py --output investigation/raw_results/correctness-full.json`:
  54 full-shape cases recorded. Standard-scale synthetic cases, six real-route
  replays, and scale 0.25 passed. Scale 4 failed the unchanged historical
  atol=0.02/rtol=0.03 test in every strategy. The artifact intentionally remains
  `status=failed`; it is not overwritten or relabeled as a successful full suite.
- `python investigation/numerical_diagnostic.py --output investigation/raw_results/numerical-stress-diagnostic.json`:
  investigates the failure using FP64 and rounded references. Token 0, column 363:
  FP64=-0.09760323, FP32=-0.09760427; rounded reference, historical PyTorch and
  grouped=-0.07275390625. Allowed error=0.02292813; observed error=0.02485037.
  This demonstrates a shared intermediate-rounding limitation of the fixed
  tolerance on scaled inputs, not a selective-only indexing error. No tolerance
  was relaxed. Performance work is confined to independently checked standard-scale
  inputs; no pretrained-quality claim follows.
- NaN-poisoned projected storage confirms light rows remain unwritten by grouped
  down and are not read by selective combination; heavy rows are populated.
- Next: exact original 60-case eager reproduction, then randomized paired
  full-block/stage/diagnostic comparisons and hardware/compiler inspection.

## Historical reproduction and CUDA timelines

- `python investigation/reproduce.py --output investigation/raw_results/reproduction-original.json`:
  all 60 original-protocol cases completed and passed correctness. Original seed,
  shape, dtype, routing distributions, 20 warmups and 100 samples retained.
  Absolute latencies differ sharply from November's power-capped measurements.
  Uniform T=512 CUDA medians: grouped 5.19936 ms, hybrid 5.45126 ms, fused 29.66784 ms.
  Uniform T=8: 4.01357 / 3.46726 / 3.71507 ms. Fixed order means the apparent
  small-batch differences require randomized confirmation. Continuous telemetry
  is stored alongside the result, not inferred from a single diagnostic snapshot.
- `python investigation/gpu_profile.py --output investigation/profiling/local/profile.json`:
  first capture succeeded but bookkeeping failed on relative-vs-absolute trace path.
  Its trace and failed record are preserved. No kernel code changed.
- Corrected run: `python investigation/gpu_profile.py --output investigation/profiling/local-v2/profile.json`.
  Nine CUDA traces completed (T=1 balanced, T=8 mixed, T=512 balanced; three strategies).
  Each grouped/hybrid call launches 19 CUDA kernels, uniformly fused 18. Sorting
  also issues DtoD copies; no route-count DtoH transfer observed. Profiler timings
  are diagnostic, not substituted for ordinary latency samples.
- Compiled PTX confirms matrix instructions in grouped down, none in direct GEMV.
  Compiler metadata: grouped down 41 registers/thread and 10,240 B shared memory;
  direct combine 48 registers/thread and 512 B shared memory. All inspected
  variants report zero spills. Default compiler pipeline stages=3. These are
  static/compiler facts, not achieved occupancy or DRAM-counter measurements.
- Randomized full-block sweep started next; profiler is disabled during timing.

## Randomized workload and stage measurements

- `python investigation/benchmarks.py full --output investigation/raw_results/controlled-full.json`:
  completed 186 rows: 62 workload configurations across three route/input/order
  seeds, each with 100 randomized rounds comparing three strategies. All timed
  standard-scale inputs passed the independent FP32 check. No configuration had
  a hybrid speedup above 1.02 on both clocks in all three trials. This descriptive
  threshold is not a prespecified statistical significance test.
- `python investigation/benchmarks.py stages --output investigation/raw_results/controlled-stages.json`:
  completed 24 rows, eight workloads and three seeds. Prepared metadata and an
  artificial precomputed-down-output control establish the size of shared
  overhead and an optimistic benefit ceiling. Isolated stage medians must not be
  added to reconstruct end-to-end time. The latter control is not deployable.
- At T=512 with no singleton experts, hybrid down has essentially the same work
  as grouped down, but hybrid combine is slower. Source inspection identifies
  its retained expert lookup and runtime branch; no extra classification kernel
  or CPU count transfer appears in the original execution path.
- `python -m ruff check investigation`: passed.
- `python -m pytest -q -c investigation/pyproject.toml investigation/tests`:
  41 CPU tests passed, including analytical workload-conservation/traffic checks.
- `python investigation/run_remaining.py`: started sequential isolated ablations,
  parameter sensitivity, graph controls, empirical calibration and fresh-cache
  first-call measurements. These runs do not overlap on the GPU.
