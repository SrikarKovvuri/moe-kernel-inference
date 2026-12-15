"""Run remaining GPU diagnostics sequentially; never contend on the local GPU."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("investigation/raw_results"))
    p.add_argument("--cache-dir", type=Path, default=Path("runs/audit-cold-cache"))
    p.add_argument("--from-step", type=int, choices=range(5), default=0)
    args = p.parse_args()
    def out(name):
        return str(args.output_dir / name)
    commands = [
        ["investigation/benchmarks.py", "ablations", "--output", out("controlled-ablations.json")],
        ["investigation/benchmarks.py", "sensitivity", "--output", out("controlled-sensitivity.json")],
        ["investigation/graph_controls.py", "--output", out("controlled-graphs.json")],
        ["investigation/calibrate.py", "--output", out("calibration.json")],
        ["investigation/cold_start.py", "--output", out("cold-start.json"),
         "--cache-dir", str(args.cache_dir)],
    ]
    for command in commands[args.from_step:]:
        print("RUN " + " ".join(command), flush=True)
        subprocess.run([sys.executable, *command], cwd=root, check=True)


if __name__ == "__main__":
    main()
