"""Reduce run 3 (pinned vLLM image, FlashInfer 0.7.6.post1) into tables: Frost
against vLLM's FlashInfer CUTLASS and CuTeDSL from decode through prefill.

python -m h100_profiling.analyze_run3 h100_profiling/results/run3 > h100_profiling/results/run3/summary.md

Same protocol as run 2: every speedup is same-card and same-process, per group the
ratio of median times, accepted at >= 1.05x on both clocks in every group.
"""

import gzip
import json
import sys
from pathlib import Path

from .analyze import table
from .analyze_run2 import ACCEPT, compare, times

ARMS = ("frost", "cutlass", "cutedsl", "triton_shipped")
PAIRS = (("frost", "cutlass"), ("frost", "cutedsl"), ("cutlass", "cutedsl"), ("cutlass", "triton_shipped"))


def load(root):
    shapes = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.json.gz")):
            if not f.name.startswith("tuning_"):
                s = json.load(gzip.open(f))
                shapes[s["shape"]["name"]] = s
    return shapes


def cutoff(pairs, shape):
    """Largest T with Frost accepted over CUTLASS at every T up to it."""
    best = 0
    for p in sorted((p for p in pairs if p["shape"] == shape and p["pair"] == "frost/cutlass"),
                    key=lambda p: p["tokens"]):
        if p["tokens"] != best + 1 and not (best == 6 and p["tokens"] == 8):
            break
        if not p["accept"]:
            break
        best = p["tokens"]
    return best


def reduce(root):
    shapes = load(root)
    out = dict(absolute=[], pairs=[], determinism=[], numerics=[], tactics=[], cutoffs={})
    for name, s in shapes.items():
        for t, row in sorted(s["tokens"].items(), key=lambda kv: int(kv[0])):
            t = int(t)
            us = times(row["samples"])
            out["absolute"].append(dict(shape=name, tokens=t, **{a: round(us[a], 2) for a in ARMS if a in us}))
            for arm, base in PAIRS:
                c = compare(row["samples"], arm, base)
                if c:
                    out["pairs"].append(dict(shape=name, tokens=t, pair=f"{arm}/{base}", **c))
            for arm, d in row.get("determinism", {}).items():
                out["determinism"].append(dict(shape=name, tokens=t, arm=arm, identical=f"{d['identical']}/{d['n']}",
                                               max_abs_diff=d["max_abs_diff"]))
            for arm, c in row["checks"].items():
                out["numerics"].append(dict(shape=name, tokens=t, arm=arm, rel_l2=c["rel_l2"], passed=c["passed"]))
            frost = row.get("tactics", {}).get("b0", {}).get("frost")
            if frost:
                out["tactics"].append(dict(shape=name, tokens=t, winners=[w["tactic"] for w in frost
                                                                         if w["key"].startswith(f"({t},")]))
        out["cutoffs"][name] = cutoff(out["pairs"], name)
    return out


def main():
    root = Path(sys.argv[1])
    r = reduce(root)
    (root / "summary.json").write_text(json.dumps(r, indent=1))
    print("# Run 3: Frost vs vLLM's FlashInfer backends, decode through prefill (one H100)\n")
    print("## Median latency (us, CUDA-graph replay, cold L2)\n")
    print(table(r["absolute"], ["shape", "tokens", *ARMS]))
    print(f"\n## Same-card speedups (accept = >= {ACCEPT}x both clocks in every group)\n")
    print(table(r["pairs"], ["shape", "tokens", "pair", "event", "wall", "min_event", "min_wall",
                             "accept", "reverse_accept"]))
    print("\n## Frost cutoff over CUTLASS (largest accepted T, contiguous from T=1)\n")
    print(table([dict(shape=k, cutoff=v) for k, v in r["cutoffs"].items()], ["shape", "cutoff"]))
    print("\n## Determinism (bitwise-identical replays)\n")
    nd = [d for d in r["determinism"] if d["identical"].split("/")[0] != d["identical"].split("/")[1]]
    print(table(nd, ["shape", "tokens", "arm", "identical", "max_abs_diff"]) if nd
          else "Every arm, shape and T replayed bitwise identically.")
    print("\n## Numerics (relative L2 against the FP32 reference; limit 0.02)\n")
    worst = {}
    for n in r["numerics"]:
        k = (n["shape"], n["arm"])
        if k not in worst or n["rel_l2"] > worst[k]["rel_l2"]:
            worst[k] = n
    print(table(sorted(worst.values(), key=lambda n: (n["shape"], n["arm"])),
                ["shape", "arm", "tokens", "rel_l2", "passed"]))
    print("\n## Frost tactics selected per T\n")
    print(table(r["tactics"], ["shape", "tokens", "winners"]))


if __name__ == "__main__":
    main()
