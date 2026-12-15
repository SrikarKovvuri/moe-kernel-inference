"""Reduce the shared-weight feasibility run: stock Frost, Frost reading the vLLM
CuTeDSL layer's own interleaved weights, and CuTeDSL, timed on one H100.

python -m h100_profiling.analyze_feas1 h100_profiling/results/feas1 \
    > h100_profiling/results/feas1/summary.md

Same protocol as runs 2 and 3: per group the ratio of median times. Go criteria:
every FMA tactic bitwise identical; interleaved Frost within 0.98-1.02x of stock Frost
on both clocks in every group; and accepted over CuTeDSL (>= 1.05x both clocks in every
group) wherever stock Frost is accepted in this run.
"""

import gzip
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .analyze import table
from .analyze_run2 import compare, group_speedups, med, times

ARMS = ("cutedsl", "frost", "frost_il", "frost_il_out")
PARITY = (("frost_il", "frost"), ("frost_il_out", "frost_il"))
BAND = (0.98, 1.02)


def parity(samples, arm, base):
    if arm not in samples or base not in samples:
        return None
    a, b = samples[arm], samples[base]
    ev, wa = group_speedups(b, a, "event"), group_speedups(b, a, "wall")
    lo, hi = min(ev + wa), max(ev + wa)
    return dict(event=round(med(ev), 4), wall=round(med(wa), 4), lo=round(lo, 4), hi=round(hi, 4),
                within=bool(BAND[0] <= lo and hi <= BAND[1]))


def tests(root, sub="flashinfer-tests"):
    junit = root / sub / "junit.xml"
    if not junit.exists():
        return None
    suite = ET.parse(junit).getroot()
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    out = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    out["failed"] = [c.get("name") for c in suite.iter("testcase")
                     if c.find("failure") is not None or c.find("error") is not None]
    return out


def reduce(root):
    out = dict(tests=tests(root), absolute=[], parity=[], vs_cutedsl=[], bitwise=[], determinism=[],
               numerics=[], tactics=[], errors=[])
    for f in sorted((root / "sweep").glob("*.json.gz")):
        if f.name.startswith("tuning_"):
            continue
        s = json.load(gzip.open(f))
        name = s["shape"]["name"]
        for k, v in s.get("notes", {}).items():
            out["errors"].append(dict(shape=name, tokens="build", arm=k, error=v))
        for t, row in sorted(s["tokens"].items(), key=lambda kv: int(kv[0])):
            t = int(t)
            for k, v in row.get("warm_errors", {}).items():
                out["errors"].append(dict(shape=name, tokens=t, arm=k, error=v[:300]))
            us = times(row["samples"])
            med_us = {a: round(us[a], 2) for a in ARMS if a in us}
            out["absolute"].append(dict(shape=name, tokens=t, **med_us))
            for arm, base in PARITY:
                p = parity(row["samples"], arm, base)
                if p:
                    out["parity"].append(dict(shape=name, tokens=t, pair=f"{arm}/{base}", **p))
            for arm in ("frost", "frost_il", "frost_il_out"):
                c = compare(row["samples"], arm, "cutedsl")
                if c:
                    out["vs_cutedsl"].append(dict(shape=name, tokens=t, arm=arm, **c))
            bw = row.get("bitwise", {}).get("b0")
            if bw:
                valid = bw["valid_tactics"]
                out["bitwise"].append(dict(
                    shape=name, tokens=t, identical=f"{bw['identical']}/{bw['compared']}",
                    fma_only=len(valid) == 16 and all("ffma" in v for v in valid),
                    shared_w13=bw["shared_w13"], shared_w2=bw["shared_w2"],
                    output_in_place=bw.get("output_in_place"), alloc_delta=bw["alloc_delta"],
                    mismatched=bw["mismatched"][:3],
                ))
            for arm, d in row.get("determinism", {}).items():
                out["determinism"].append(
                    dict(shape=name, tokens=t, arm=arm, identical=f"{d['identical']}/{d['n']}"))
            for arm, c in row["checks"].items():
                out["numerics"].append(
                    dict(shape=name, tokens=t, arm=arm, rel_l2=c["rel_l2"], passed=c["passed"]))
            tac = row.get("tactics", {}).get("b0", {})
            pick = {a: [w["tactic"] for w in tac.get(a, []) if w["key"].startswith(f"({t},")]
                    for a in ("frost", "frost_il", "frost_il_out")}
            pick = {a: v for a, v in pick.items() if v}
            if pick:
                out["tactics"].append(dict(shape=name, tokens=t, **pick))
    return out


def complete(fraction):
    done, total = fraction.split("/")
    return done == total


def verdict(r):
    bit = bool(r["bitwise"]) and all(
        complete(b["identical"]) and b["fma_only"] and b["shared_w13"] and b["shared_w2"]
        and b["output_in_place"] is not False
        for b in r["bitwise"]
    )
    par = [p for p in r["parity"] if p["pair"] == "frost_il/frost"]
    won = {arm: {(c["shape"], c["tokens"]) for c in r["vs_cutedsl"]
                 if c["arm"] == arm and c["accept"]}
           for arm in ("frost", "frost_il")}
    lost = sorted(won["frost"] - won["frost_il"])
    t = r["tests"]
    return dict(tests_pass=bool(t) and not t["failures"] and not t["errors"], bitwise=bit,
                parity=bool(par) and all(p["within"] for p in par),
                keeps_advantage=not lost, lost=lost)


def main():
    root = Path(sys.argv[1])
    r = reduce(root)
    r["verdict"] = verdict(r)
    (root / "summary.json").write_text(json.dumps(r, indent=1, default=str))
    v = r["verdict"]
    print("# Shared-weight feasibility: Frost on the CuTeDSL layer's own weights (one H100)\n")
    gates = ("tests_pass", "bitwise", "parity", "keeps_advantage")
    print(table([dict(criterion=k, result=v[k]) for k in gates], ["criterion", "result"]))
    if v["lost"]:
        print(f"\nStock Frost accepted but interleaved Frost not: {v['lost']}")
    print("\n## FlashInfer tests (patch + BF16 regression subset)\n")
    print(json.dumps(r["tests"]))
    if r["errors"]:
        print("\n## Errors\n")
        print(table(r["errors"], ["shape", "tokens", "arm", "error"]))
    print("\n## Median latency (us, CUDA-graph replay, cold L2)\n")
    print(table(r["absolute"], ["shape", "tokens", *ARMS]))
    print(f"\n## Parity (base/arm per group; within = every group on both clocks in {BAND})\n")
    print(table(r["parity"], ["shape", "tokens", "pair", "event", "wall", "lo", "hi", "within"]))
    print("\n## Against CuTeDSL (accept = >= 1.05x both clocks in every group)\n")
    print(table(r["vs_cutedsl"],
                ["shape", "tokens", "arm", "event", "wall", "min_event", "min_wall", "accept"]))
    print("\n## Bitwise, sharing and memory\n")
    print(table(r["bitwise"], ["shape", "tokens", "identical", "fma_only", "shared_w13",
                               "shared_w2", "output_in_place", "alloc_delta", "mismatched"]))
    print("\n## Determinism (bitwise-identical replays)\n")
    nd = [d for d in r["determinism"] if not complete(d["identical"])]
    print(table(nd, ["shape", "tokens", "arm", "identical"]) if nd
          else "Every arm, shape and T replayed bitwise identically.")
    print("\n## Numerics (worst relative L2 against the FP32 reference; limit 0.02)\n")
    worst = {}
    for n in r["numerics"]:
        k = (n["shape"], n["arm"])
        if k not in worst or n["rel_l2"] > worst[k]["rel_l2"]:
            worst[k] = n
    print(table(sorted(worst.values(), key=lambda n: (n["shape"], n["arm"])),
                ["shape", "arm", "tokens", "rel_l2", "passed"]))
    print("\n## Frost tactics selected per T\n")
    print(table(r["tactics"], ["shape", "tokens", "frost", "frost_il", "frost_il_out"]))


if __name__ == "__main__":
    main()
