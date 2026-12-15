#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:?Usage: bash occupancy_specialized_down/reproduce.sh NEW_OUTPUT_DIRECTORY}"
py="${PYTHON:-python}"
if [[ -e "$out" ]]; then
    echo "Refusing to overwrite existing output: $out" >&2
    exit 1
fi
mkdir -p "$out"
"$py" investigation/environment/collect.py --output "$out/environment.json"
export PHASEMOE_INVESTIGATION_ENVIRONMENT="$out/environment.json"
"$py" investigation/benchmarks.py ablations --output "$out/reproduction-legacy.json"
"$py" occupancy_specialized_down/probe_backends.py --output "$out/backends.json"
"$py" -m pytest -q -c occupancy_specialized_down/pyproject.toml occupancy_specialized_down/tests
"$py" occupancy_specialized_down/run_experiment.py tune --output "$out/tuning.json"
"$py" occupancy_specialized_down/run_experiment.py confirm --tuning "$out/tuning.json" --output "$out/confirmation.json"
"$py" occupancy_specialized_down/row_reuse.py --output "$out/row-reuse.json"
"$py" occupancy_specialized_down/summarize.py --tuning "$out/tuning.json" --confirmation "$out/confirmation.json" --row-reuse "$out/row-reuse.json" --output-dir "$out/reports"
echo "Isolated comparison complete. Read $out/reports/decisions.json before drawing a dispatch conclusion."
