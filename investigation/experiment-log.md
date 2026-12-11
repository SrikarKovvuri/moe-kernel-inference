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
