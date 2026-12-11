"""Run the original 60-case eager protocol unchanged, with external telemetry."""

import bootstrap  # noqa: F401

# isort: split

import argparse
from pathlib import Path

from phasemoe.benchmark import main as original_benchmark

from common import TelemetryLog


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Refusing to overwrite results")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TelemetryLog(args.output.with_suffix(".telemetry.csv")):
        original_benchmark([
            "--preset", "olmoe", "--device", "cuda", "--dtype", "bfloat16",
            "--tokens", "1", "8", "32", "128", "512",
            "--distributions", "uniform", "balanced", "skewed",
            "--backends", "torch", "triton_grouped", "triton_hybrid", "triton_fused",
            "--warmup", "20", "--repetitions", "100", "--output", str(args.output),
        ])


if __name__ == "__main__":
    main()
