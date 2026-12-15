"""Reduce the flashinfer_frost backend's GPU job: vLLM's tests for the backend and for
the CuTeDSL experts it falls back to, then stock Frost against Frost on the CuTeDSL
layer's weights, both autotuned and both forced to the same tactic.

python -m h100_profiling.analyze_hybrid1 h100_profiling/results/hybrid1 \
    > h100_profiling/results/hybrid1/summary.md

Go criteria: every vLLM test passes and none of the backend's own tests is skipped
(the module skips itself without a FlashInfer whose Frost reads grouped rows); with
both arms forced to the same tactic, Frost on the CuTeDSL weights is within
0.98-1.02x of stock Frost on both clocks in every group.
"""

import gzip
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .analyze import table
from .analyze_feas1 import ARMS, complete, parity, reduce, tests

BACKEND_TESTS = "test_flashinfer_frost_moe"
# The job's own test run, then any rerun (the `gpu_tests` plan); a rerun's modules
# replace the earlier counts.
TEST_RUNS = ("vllm-tests", "gpu-tests")


def module_counts(root):
    """Per test module: passed, failed and skipped cases, from the latest run with it."""
    latest = {}
    for sub in TEST_RUNS:
        junit = root / sub / "junit.xml"
        if not junit.exists():
            continue
        counts = {}
        for case in ET.parse(junit).getroot().iter("testcase"):
            module = case.get("classname", "").rsplit(".", 1)[-1] or case.get("name", "")
            c = counts.setdefault(module, dict(run=sub, passed=0, failed=0, skipped=0))
            if case.find("failure") is not None or case.find("error") is not None:
                c["failed"] += 1
            elif case.find("skipped") is not None:
                c["skipped"] += 1
            else:
                c["passed"] += 1
        latest.update(counts)
    return latest


def pinned(root):
    rows = []
    for f in sorted((root / "sweep").glob("*.json.gz")):
        if f.name.startswith("tuning_"):
            continue
        s = json.load(gzip.open(f))
        for t, row in sorted(s["tokens"].items(), key=lambda kv: int(kv[0])):
            pin = row.get("pinned", {}).get("b0")
            for tac in (pin or {}).get("tactics", []):
                p = parity(pin["samples"], f"frost_il@{tac}", f"frost@{tac}")
                if p:
                    rows.append(dict(shape=s["shape"]["name"], tokens=int(t), tactic=tac, **p))
    return rows


def main():
    root = Path(sys.argv[1])
    r = reduce(root)
    r["test_runs"] = {sub: tests(root, sub) for sub in TEST_RUNS if (root / sub).exists()}
    modules = r["tests"] = module_counts(root)
    backend = modules.get(BACKEND_TESTS, dict(passed=0, skipped=0))
    r["pinned"] = pinned(root)
    r["verdict"] = dict(
        tests_pass=backend["passed"] > 0 and not backend["skipped"]
        and not any(m["failed"] for m in modules.values()),
        same_tactic_parity=bool(r["pinned"]) and all(p["within"] for p in r["pinned"]),
    )
    (root / "summary.json").write_text(json.dumps(r, indent=1, default=str))
    print("# flashinfer_frost backend: vLLM tests and same-tactic parity (one H100)\n")
    print(table([dict(criterion=k, result=v) for k, v in r["verdict"].items()], ["criterion", "result"]))
    print("\n## vLLM tests (latest run per module)\n")
    print(table([dict(module=k, **v) for k, v in sorted(modules.items())],
                ["module", "run", "passed", "failed", "skipped"]))
    print("\nEvery run:", json.dumps(r["test_runs"]))
    if r["errors"]:
        print("\n## Errors\n")
        print(table(r["errors"], ["shape", "tokens", "arm", "error"]))
    print("\n## Same tactic: Frost on CuTeDSL's weights vs stock Frost (base/arm per group)\n")
    print(table(r["pinned"], ["shape", "tokens", "tactic", "event", "wall", "lo", "hi", "within"]))
    print("\n## Autotuned: median latency (us, CUDA-graph replay, cold L2)\n")
    print(table(r["absolute"], ["shape", "tokens", *(a for a in ARMS if a != "frost_il_out")]))
    print("\n## Autotuned: Frost on CuTeDSL's weights vs stock Frost\n")
    print(table(r["parity"], ["shape", "tokens", "pair", "event", "wall", "lo", "hi", "within"]))
    print("\n## Autotuned: against CuTeDSL (accept = >= 1.05x both clocks in every group)\n")
    print(table(r["vs_cutedsl"],
                ["shape", "tokens", "arm", "event", "wall", "min_event", "min_wall", "accept"]))
    print("\n## Determinism (bitwise-identical replays)\n")
    nd = [d for d in r["determinism"] if not complete(d["identical"])]
    print(table(nd, ["shape", "tokens", "arm", "identical"]) if nd
          else "Every arm, shape and T replayed bitwise identically.")
    print("\n## Frost tactics selected per T\n")
    print(table(r["tactics"], ["shape", "tokens", "frost", "frost_il"]))


if __name__ == "__main__":
    main()
