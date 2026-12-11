"""Verify recorded samples, expected numerical failure, input hashes and source history."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "investigation"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    return json.loads(path.read_text())


@lru_cache(None)
def versions(path):
    matches = {}
    for revision in git("log", "--all", "--format=%H", "--", path).decode().splitlines():
        try:
            data = git("show", f"{revision}:{path}")
        except subprocess.CalledProcessError:
            continue
        matches.setdefault(digest(data), revision)
    return matches


def check_timing(timing, expected):
    count = 0
    for clocks in timing["strategies"].values():
        for key in ("event", "wall"):
            stats = clocks[key]
            samples = stats["samples_ms"]
            assert len(samples) == expected
            assert all(math.isfinite(v) and v >= 0 for v in samples)
            assert math.isclose(statistics.median(samples), stats["median_ms"], rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(statistics.mean(samples), stats["mean_ms"], rel_tol=1e-12, abs_tol=1e-12)
            count += len(samples)
    return count


def no_failed_checks(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "passed":
                assert item is True
            no_failed_checks(item)
    elif isinstance(value, list):
        for item in value:
            no_failed_checks(item)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=BASE / "reports/evidence-verification.json")
    args = p.parse_args()
    report = {"status": "complete", "git_head": git("rev-parse", "HEAD").decode().strip(),
              "checks": [], "source_revisions": {}, "timing_scalar_samples_checked": 0}
    subprocess.run([sys.executable, str(ROOT / "approach_1_individual_kernel_fusion/verify_snapshot.py")], check=True)
    assert not git("diff", "2c4c6a4184f9c5fea39a1262e16667febe6c07bb", "--", "src", "tests", "scripts", "configs", "requirements", "pyproject.toml")
    report["checks"].append("Historical 13-file snapshot verified; root source/tests/scripts/config/environment unchanged")
    for entry in read(BASE / "inputs/manifest.json"):
        assert hashlib.sha256((BASE / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    report["checks"].append("All eight preserved route/capture files match original Git hashes")
    dependencies = {
        "correctness-full.json": ["correctness.py"],
        "numerical-stress-diagnostic.json": ["numerical_diagnostic.py"],
        "controlled-full.json": ["benchmarks.py", "diagnostic_kernels.py"],
        "controlled-stages.json": ["benchmarks.py", "diagnostic_kernels.py"],
        "controlled-ablations.json": ["benchmarks.py", "diagnostic_kernels.py"],
        "controlled-sensitivity.json": ["benchmarks.py", "diagnostic_kernels.py"],
        "controlled-graphs.json": ["graph_controls.py", "benchmarks.py", "diagnostic_kernels.py"],
        "calibration.json": ["calibrate.py"],
        "cold-start.json": ["cold_start.py"],
    }
    expected_rows = {"full": 186, "stages": 24, "ablations": 24, "sensitivity": 9, "graphs": 24}
    for name, count in expected_rows.items():
        data = read(BASE / "raw_results" / f"controlled-{name}.json")
        assert data["status"] == "complete" and len(data["rows"]) == count
        for row in data["rows"]:
            assert sum(row["occupancy"]["counts"]) == row["tokens"] * 8
            no_failed_checks(row.get("correctness", row.get("checks", {})))
            no_failed_checks(row.get("details", {}))
            report["timing_scalar_samples_checked"] += check_timing(row["timing"], 40 if name == "graphs" else 100)
        report["checks"].append(f"{name}: {count} rows, conserved assignments, passing prechecks and valid raw timing summaries")
    correctness = read(BASE / "raw_results/correctness-full.json")
    assert correctness["status"] == "failed" and len(correctness["rows"]) == 54
    failures = []
    for row in correctness["rows"]:
        for name, result in row["strategies"].items():
            assert result["fp32_math"]["finite"]
            if "repeated_bitwise_equal" in result:
                assert result["repeated_bitwise_equal"]
            if not result["fp32_math"]["passed"]:
                assert row["input_scale"] == 4 and row["occupancy"]["tokens"] == 8
                failures.append(name)
    assert len(failures) == 7
    report["checks"].append("Known scale-4 numerical failure retained in seven variants; other cases pass; all finite; original strategies repeat-identical")
    calibration = read(BASE / "raw_results/calibration.json")
    assert len(calibration["rows"]) == 4
    report["timing_scalar_samples_checked"] += check_timing(calibration["calibration"], 100)
    for row in calibration["rows"]:
        no_failed_checks(row["correctness"])
        report["timing_scalar_samples_checked"] += check_timing(row["timing"], 100)
    cold = read(BASE / "raw_results/cold-start.json")
    assert len(cold["rows"]) == 3 and all(r["first_call_wall_ms"] > 0 for r in cold["rows"])
    report["timing_scalar_samples_checked"] += check_timing(cold["steady_state"], 100)
    reproduction = read(BASE / "raw_results/reproduction-original.json")
    assert reproduction["status"] == "complete" and len(reproduction["results"]) == 60
    report["checks"].append("Original reproduction has 60 cases; calibration and fresh-cache raw timing summaries verified")
    for name, scripts in dependencies.items():
        data = read(BASE / "raw_results" / name)
        if name != "correctness-full.json":
            assert data["status"] == "complete"
        paths = ["investigation/" + s for s in (scripts + ["bootstrap.py", "common.py", "workloads.py"])]
        paths += [p for p in data["source_sha256_lf"] if p.startswith("approach_1_")]
        matches = {}
        for path in paths:
            wanted = data["source_sha256_lf"][path]
            assert wanted in versions(path), f"Executed dependency not recoverable from Git: {name}, {path}, {wanted}"
            matches[path] = {"sha256_lf": wanted, "recoverable_at_commit": versions(path)[wanted]}
        report["source_revisions"][name] = matches
    prof = read(BASE / "profiling/local-v2/profile.json")
    assert prof["status"] == "complete" and len(prof["rows"]) == 9
    for row in prof["rows"]:
        assert row["timeline"]["kernels_per_call"] == (18 if row["strategy"] == "fused" else 19)
        assert (ROOT / row["trace"]).is_file()
    for path in ("investigation/gpu_profile.py", "investigation/diagnostic_kernels.py", "investigation/common.py"):
        wanted = prof["source_sha256_lf"][path]
        assert wanted in versions(path)
        report["source_revisions"].setdefault("profile.json", {})[path] = {
            "sha256_lf": wanted, "recoverable_at_commit": versions(path)[wanted]}
    report["checks"].append("Nine profiler traces present with observed 19/19/18 launches; executed measurement dependencies recoverable in Git")
    resources = read(BASE / "profiling/resource-limits/resources.json")
    assert resources["status"] == "complete" and len(resources["rows"]) == 7
    for row in resources["rows"]:
        assert (ROOT / row["layout_path"]).is_file() and (ROOT / row["ptx_path"]).is_file()
        assert 0 < row["driver_theoretical_warp_occupancy_fraction"] <= 1
    for path in ("investigation/resource_limits.py", "investigation/gpu_profile.py", "investigation/diagnostic_kernels.py"):
        wanted = resources["source_sha256_lf"][path]
        assert wanted in versions(path)
        report["source_revisions"].setdefault("resources.json", {})[path] = {
            "sha256_lf": wanted, "recoverable_at_commit": versions(path)[wanted]}
    report["checks"].append("Seven loaded-kernel resource ceilings have compiler artifacts and recoverable source")
    report["provenance_scope"] = "Recorded executed dependencies are mapped to Git versions. Whole-tree snapshots also hash unrelated scripts under development; those unused drafts are not asserted to have been executed or preserved."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "source_revisions"}, indent=2))


if __name__ == "__main__":
    main()
