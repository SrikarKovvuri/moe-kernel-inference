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
