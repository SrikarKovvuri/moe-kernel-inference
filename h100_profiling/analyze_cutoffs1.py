"""Reduce the flashinfer_frost cutoff run: the backend timed through vLLM against CuTeDSL
at every Frost-sized batch (decode/) and at batches past every cutoff (large/).

python -m h100_profiling.analyze_cutoffs1 h100_profiling/results/cutoffs1 \
    > h100_profiling/results/cutoffs1/summary.md

A shape's measured cutoff is the largest T such that, at every T up to it, the backend
beats CuTeDSL by at least 5% on both clocks in every group, real-routing groups included
(Qwen3.5). The recommended cutoff also stays within the cells that passed in all three
earlier kernel-level runs. Past the cutoff the backend should match CuTeDSL within
0.98-1.02x on both clocks in every group.
"""

import gzip
import json
import sys
from pathlib import Path

from .analyze import table
from .analyze_feas1 import complete, parity
from .analyze_run2 import compare, times

BACKEND, BASE, RAW = "flashinfer_frost", "cutedsl", "frost_il"
# Largest T passing against CuTeDSL in run3, feas1 and hybrid1 alike (report section 2.11).
KERNEL_CUTOFFS = {"olmoe": 1, "qwen3": 2, "qwen35": 4}


def sweeps(root, name):
    for f in sorted((root / name).glob("*.json.gz")):
        if not f.name.startswith("tuning_"):
            yield json.load(gzip.open(f))


def reduce(root):
    out = dict(decode=[], large=[], absolute=[], determinism=[], numerics=[], errors=[])
    for name in ("decode", "large"):
        for s in sweeps(root, name):
            shape = s["shape"]["name"]
            for k, v in s.get("notes", {}).items():
                out["errors"].append(dict(shape=shape, tokens="build", arm=k, error=v))
            for t, row in sorted(s["tokens"].items(), key=lambda kv: int(kv[0])):
                t = int(t)
                for k, v in row.get("warm_errors", {}).items():
                    out["errors"].append(dict(shape=shape, tokens=t, arm=k, error=v[:300]))
                us = times(row["samples"])
                out["absolute"].append(dict(shape=shape, tokens=t, **{a: round(v, 2) for a, v in us.items()}))
                for arm, d in row.get("determinism", {}).items():
                    out["determinism"].append(
                        dict(shape=shape, tokens=t, arm=arm, identical=f"{d['identical']}/{d['n']}"))
                for arm, c in row["checks"].items():
                    out["numerics"].append(dict(shape=shape, tokens=t, arm=arm, rel_l2=c["rel_l2"],
                                                passed=c["passed"]))
                if name == "large":
                    p = parity(row["samples"], BACKEND, BASE)
                    if p:
                        out["large"].append(dict(shape=shape, tokens=t, **p))
                    continue
                uniform = compare(row["samples"], BACKEND, BASE)
                if not uniform:
                    continue
                real = (row.get("real") or {}).get("b0")
                real = compare(real["samples"], BACKEND, BASE) if real else None
                raw = compare(row["samples"], RAW, BASE)
                overhead = parity(row["samples"], BACKEND, RAW)
                out["decode"].append(dict(
                    shape=shape, tokens=t,
                    event=uniform["event"], min_event=uniform["min_event"], min_wall=uniform["min_wall"],
                    real_min=None if real is None else min(real["min_event"], real["min_wall"]),
                    accept=uniform["accept"] and (real is None or real["accept"]),
                    raw_event=raw and raw["event"], raw_accept=raw and raw["accept"],
                    vs_raw=overhead and overhead["event"], vs_raw_lo=overhead and overhead["lo"],
                ))
    return out


def cutoffs(decode):
    res = {}
    for shape in sorted({r["shape"] for r in decode}):
        rows = sorted((r for r in decode if r["shape"] == shape), key=lambda r: r["tokens"])
        measured = 0
        for r in rows:
            if not r["accept"]:
                break
            measured = r["tokens"]
        res[shape] = dict(measured=measured, kernel=KERNEL_CUTOFFS.get(shape, 0),
                          recommended=min(measured, KERNEL_CUTOFFS.get(shape, 0)))
    return res


def main():
    root = Path(sys.argv[1])
    r = reduce(root)
    r["cutoffs"] = cutoffs(r["decode"])
    r["verdict"] = dict(
        large_matches_cutedsl=bool(r["large"]) and all(p["within"] for p in r["large"]),
        deterministic=bool(r["determinism"]) and all(complete(d["identical"]) for d in r["determinism"]),
        numerics_pass=bool(r["numerics"]) and all(n["passed"] for n in r["numerics"]),
    )
    (root / "summary.json").write_text(json.dumps(r, indent=1, default=str))
    print("# flashinfer_frost cutoffs: the backend through vLLM against CuTeDSL (one H100)\n")
    print(table([dict(criterion=k, result=v) for k, v in r["verdict"].items()], ["criterion", "result"]))
    print("\n## Cutoffs (largest T passing at every T up to it)\n")
    print(table([dict(shape=k, **v) for k, v in r["cutoffs"].items()],
                ["shape", "measured", "kernel", "recommended"]))
    if r["errors"]:
        print("\n## Errors\n")
        print(table(r["errors"], ["shape", "tokens", "arm", "error"]))
    print("\n## Decode: backend over CuTeDSL; raw Frost kernel for comparison\n")
    print("min_* are the worst uniform group; real_min the worst real-routing group (either clock); "
          "vs_raw is raw-kernel time over backend time.\n")
    print(table(r["decode"], ["shape", "tokens", "event", "min_event", "min_wall", "real_min", "accept",
                              "raw_event", "raw_accept", "vs_raw", "vs_raw_lo"]))
    print("\n## Large batches: backend against CuTeDSL (base/arm per group)\n")
    print(table(r["large"], ["shape", "tokens", "event", "wall", "lo", "hi", "within"]))
    print("\n## Median latency (us, CUDA-graph replay, cold L2)\n")
    print(table(r["absolute"], ["shape", "tokens", BASE, BACKEND, RAW]))
    print("\n## Determinism (bitwise-identical replays)\n")
    nd = [d for d in r["determinism"] if not complete(d["identical"])]
    print(table(nd, ["shape", "tokens", "arm", "identical"]) if nd
          else "Every arm, shape and T replayed bitwise identically.")


if __name__ == "__main__":
    main()
