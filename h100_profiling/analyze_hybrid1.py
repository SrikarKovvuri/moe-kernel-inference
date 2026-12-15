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


def backend_cases(root):
    """(ran, skipped) test cases of the backend's own module."""
    junit = root / "vllm-tests" / "junit.xml"
    if not junit.exists():
        return 0, []
    ran, skipped = 0, []
    for case in ET.parse(junit).getroot().iter("testcase"):
        name = f"{case.get('classname', '')}.{case.get('name', '')}"
        if BACKEND_TESTS not in name:
            continue
        if case.find("skipped") is not None:
            skipped.append(name)
        else:
            ran += 1
    return ran, skipped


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
    t = r["tests"] = tests(root, "vllm-tests")
    ran, skipped = backend_cases(root)
    if t:
        t.update(backend_ran=ran, backend_skipped=skipped)
    r["pinned"] = pinned(root)
    r["verdict"] = dict(
        tests_pass=bool(t) and ran > 0 and not (t["failures"] or t["errors"] or skipped),
        same_tactic_parity=bool(r["pinned"]) and all(p["within"] for p in r["pinned"]),
    )
    (root / "summary.json").write_text(json.dumps(r, indent=1, default=str))
    print("# flashinfer_frost backend: vLLM tests and same-tactic parity (one H100)\n")
    print(table([dict(criterion=k, result=v) for k, v in r["verdict"].items()], ["criterion", "result"]))
    print("\n## vLLM tests (backend, backend selection, CuTeDSL SM90 experts)\n")
    print(json.dumps(t))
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
