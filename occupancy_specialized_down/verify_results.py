"""Audit samples, frozen selection, catalog budget and recoverable source history."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

from analysis_core import SPECIALIZED, validate

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "investigation"))
from verify_evidence import check_timing, git, no_failed_checks, versions  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def check_graph(row):
    calls = row["graph"]["calls_per_graph"]
    for name, clocks in row["graph"]["strategies"].items():
        for clock, stats in clocks.items():
            raw = row["graph"]["unscaled_replay_timings"][name][clock]["samples_ms"]
            assert all(math.isclose(a * calls, b, rel_tol=1e-12)
                       for a, b in zip(stats["samples_ms"], raw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "reports/evidence-verification.json")
    args = parser.parse_args()
    report = {"git_head": git("rev-parse", "HEAD").decode().strip(), "checks": [],
              "source_revisions": {}, "timing_scalar_samples_checked": 0}
    subprocess.run([sys.executable, str(ROOT / "approach_1_individual_kernel_fusion/verify_snapshot.py")], check=True)
    assert not git("diff", "e25128bb9c7c303957203254af6ad551b512eb02", "--",
                   "src", "tests", "scripts", "configs", "requirements", "pyproject.toml",
                   "approach_1_individual_kernel_fusion", "investigation")
    report["checks"].append("Original midpoint, historical snapshot, investigation source and results unchanged")
    tuning = read(BASE / "raw_results/tuning.json")
    confirmation = read(BASE / "raw_results/confirmation.json")
    validate(confirmation, tuning)
    report["checks"].append("30 tuning cases and 90 confirmation rows; frozen source/configuration and independent seeds verified")
    catalog = read(BASE / "tuning-catalog.json")
    for row in tuning["rows"]:
        for family, expected in catalog[str(row["tokens_per_expert"])].items():
            entries = [r for r in row["attempts"].values() if r["family"] == family]
            assert len(entries) == len(expected) <= 12
            assert [r["config"] for r in entries] == expected
        for family, selected in row["selected"].items():
            candidates = {key: row["graph"]["strategies"][key]["event"]["median_ms"]
                          for key, detail in row["attempts"].items() if detail["family"] == family and detail["supported"]}
            assert selected["tuning_label"] == min(candidates, key=candidates.get)
        best = min((f for f in SPECIALIZED if f in row["selected"]),
                   key=lambda f: row["selected"][f]["tuning_graph_event_ms"])
        assert best == row["best_specialized_family"]
    report["checks"].append("Declared <=12 configurations per family and every frozen minimum verified against raw tuning")
    expected_rows = {"reproduction-legacy.json": 24, "smoke.json": 7,
                     "tuning.json": 30, "confirmation.json": 90, "row-reuse.json": 24}
    source_pairs = set()
    for filename, count in expected_rows.items():
        data = read(BASE / "raw_results" / filename)
        assert data["status"] == "complete" and len(data["rows"]) == count
        source_pairs.update(data["source_sha256_lf"].items())
        for row in data["rows"]:
            no_failed_checks(row)
            if "graph" in row:
                check_graph(row)
                report["timing_scalar_samples_checked"] += check_timing(row["graph"], 20 if filename in ("tuning.json", "smoke.json") else 60)
            if "eager" in row:
                report["timing_scalar_samples_checked"] += check_timing(row["eager"], 100)
            if "timing" in row:
                report["timing_scalar_samples_checked"] += check_timing(row["timing"], 100)
        report["checks"].append(f"{filename}: {count} rows, passing checks, raw sample summaries and graph scaling verified")
    for path, digest in sorted(source_pairs):
        revision = versions(path).get(digest)
        if not revision:
            raise RuntimeError(f"Recorded source is not recoverable through Git history: {path} {digest}")
        report["source_revisions"].setdefault(path, {})[digest] = revision
    decisions = read(BASE / "reports/decisions.json")
    for path, digest in decisions["input_sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    report["checks"].append("Every source hash in the five timing artifacts is recoverable from Git; decisions match input hashes")
    report["status"] = "complete"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "source_revisions"}, indent=2))


if __name__ == "__main__":
    main()
