#!/usr/bin/env bash
set -euo pipefail

approach_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$approach_dir"
export PYTHONPATH="$approach_dir/src"
python_bin="${PYTHON:-python}"
mode="${1:-help}"
if (($#)); then shift; fi

case "$mode" in
  test)
    exec "$python_bin" -m pytest -q tests "$@"
    ;;
  cpu-smoke)
    exec "$python_bin" -m phasemoe.benchmark \
      --preset tiny --device cpu --tokens 1 8 --backends torch \
      --warmup 1 --repetitions 3 --output runs/cpu-smoke.json "$@"
    ;;
  gpu-smoke)
    exec "$python_bin" -m phasemoe.benchmark \
      --preset tiny --device cuda --dtype bfloat16 --tokens 0 1 8 17 \
      --distributions uniform balanced skewed --backends triton_grouped triton_fused \
      --warmup 1 --repetitions 3 --output runs/gpu-smoke.json "$@"
    ;;
  benchmark)
    exec "$python_bin" -m phasemoe.benchmark \
      --preset olmoe --device cuda --dtype bfloat16 --tokens 1 8 32 128 512 \
      --distributions uniform balanced skewed --backends triton_grouped triton_fused \
      --warmup 20 --repetitions 100 --output runs/grouped-vs-fused.json "$@"
    ;;
  help|--help|-h)
    printf '%s\n' 'Usage: bash run.sh {test|cpu-smoke|gpu-smoke|benchmark} [extra arguments]' \
      'Set PYTHON to your environment python executable. Outputs go under this folder/runs.'
    ;;
  *)
    printf 'Unknown mode: %s\n' "$mode" >&2
    exit 2
    ;;
esac
