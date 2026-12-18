"""Reduce a pulled run into tables and the decision gate.

python -m h100_profiling.analyze h100_profiling/results/run1 > h100_profiling/results/run1/summary.md
"""

import csv
import gzip
import json
import statistics
import sys
from pathlib import Path

from .shapes import SHAPES, TOKENS

GATE = 0.08
DEFAULT = "cutedsl"
ANCHOR = "triton_shipped"


def med(groups, clock="event"):
    return statistics.median(statistics.median(g[clock]) for g in groups)


def load(root):
    data = {}
    for f in sorted(root.glob("*/*.json.gz")):
        if f.name.startswith("tuning_"):
            continue
        d = json.load(gzip.open(f))
        image = "fi" if "fi" in f.parent.name.split("-") else "vllm"
        data.setdefault(d["shape"]["name"], {})[image] = d
    ceilings = {}
    for f in root.glob("*/ceiling.json"):
        ceilings[f.parent.name] = json.loads(f.read_text())
    return data, ceilings


def bandwidth(ceiling, nbytes):
    """Read bandwidth (GB/s) measured at the nearest buffer size."""
    row = min(ceiling, key=lambda r: abs(r["mb"] * 1e6 - nbytes))
    return max(row["gbs"], row.get("torch_sum_gbs", 0))


def table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def reduce(root):
    data, ceilings = load(root)
    summary = dict(ceilings=ceilings, cells=[], failed={})
    for name in SHAPES:
        if name not in data:
            continue
        shape = SHAPES[name]
        v, fi = data[name].get("vllm"), data[name].get("fi")
        ceiling = ceilings.get(f"vllm-{name}") or next(iter(ceilings.values()), None)
        for t in TOKENS:
            key = str(t)
            if not v or key not in v["tokens"]:
                continue
            row = v["tokens"][key]
            times, checks = {}, {}
            for arm, groups in row["samples"].items():
                if "#b" in arm:
                    continue
                times[arm] = med(groups)
                checks[arm] = row["checks"].get(arm, {}).get("passed")
            if fi and key in fi["tokens"] and ANCHOR in fi["tokens"][key]["samples"]:
                frow = fi["tokens"][key]
                scale = times.get(ANCHOR, 0) / med(frow["samples"][ANCHOR]) if ANCHOR in times else 1.0
                for arm, groups in frow["samples"].items():
                    if arm == ANCHOR or "#b" in arm:
                        continue
                    label = arm if arm == "colonels" else f"{arm}@fi-new"
                    times[label] = med(groups) * scale
                    checks[label] = frow["checks"].get(arm, {}).get("passed")
            same_card = None
            if fi and key in fi["tokens"]:
                fs = fi["tokens"][key]["samples"]
                if "colonels" in fs and "cutedsl" in fs:
                    same_card = round(med(fs["cutedsl"]) / med(fs["colonels"]), 3)
            valid = {a: us for a, us in times.items() if checks.get(a)}
            for a in times:
                if not checks.get(a):
                    summary["failed"].setdefault(f"{name}/T{t}", []).append(a)
            if not valid:
                continue
            default = valid.get(DEFAULT)
            active = statistics.mean(row["active_experts"])
            nbytes = active * shape.expert_bytes
            floor = nbytes / (bandwidth(ceiling, nbytes) * 1e3) if ceiling else None
            router = row.get("router_us", 0.0)
            bf16 = {a: us for a, us in valid.items() if a != "fp8_triton"}
            best16 = min(bf16, key=bf16.get)
            cell = dict(
                shape=name, tokens=t, active=round(active, 1), router_us=round(router, 2),
                default_us=round(default, 2) if default else None,
                best=best16, best_us=round(bf16[best16], 2),
                fp8_us=round(valid["fp8_triton"], 2) if "fp8_triton" in valid else None,
                floor_us=round(floor, 2) if floor else None,
                times={a: round(us, 2) for a, us in sorted(valid.items(), key=lambda kv: kv[1])},
                triton=row.get("triton"),
                colonels_speedup_same_card=same_card,
            )
            if default:
                cell["switch_gain"] = round((default - bf16[best16]) / (router + default), 4)
            if floor:
                cell["kernel_headroom"] = round((bf16[best16] - floor) / (router + bf16[best16]), 4)
                cell["default_headroom"] = (
                    round((default - floor) / (router + default), 4) if default else None
                )
            summary["cells"].append(cell)
    return summary


def nsys_split(root):
    rows = []
    for f in sorted(root.glob("*/nsys_*.json")):
        if f.name.endswith("_notes.json"):
            continue
        shape = f.stem.removeprefix("nsys_")
        for r in json.loads(f.read_text()):
            ks = sorted(r["per_kernel"], key=lambda k: -k["us"])
            big = sorted(ks[:2], key=lambda k: k["pos"])
            fc1 = big[0]["us"] if big else 0
            fc2 = big[1]["us"] if len(big) > 1 else 0
            rows.append(dict(
                shape=shape, arm=r["arm"], tokens=r["tokens"], kernels=r["kernels"],
                span_us=round(r["span_us"], 2), fc1_us=round(fc1, 2), fc2_us=round(fc2, 2),
                helpers_us=round(r["busy_us"] - fc1 - fc2, 2), gaps_us=round(r["gap_us"], 2),
            ))
    return rows


NCU_KEYS = {
    "gpu__time_duration.sum": "us",
    "dram__bytes_read.sum": "read_mb",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active": "tensor_pct",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio": "long_sb_per_issue",
    "launch__grid_size": "grid",
}
SCALE = {"nsecond": 1e-3, "usecond": 1, "msecond": 1e3, "byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1,
         "Gbyte": 1e3}


def ncu_rows(root):
    """Kernels from the full Nsight Compute re-export (cold caches, boost clocks)."""
    rows = []
    for f in sorted(root.glob("*/ncu_*_raw.csv")):
        recs = list(csv.DictReader(f.open()))
        if len(recs) < 2:
            continue
        units, recs = recs[0], recs[1:]
        shape, arm = f.stem.removeprefix("ncu_").removesuffix("_raw").split("_", 1)
        for i, r in enumerate(recs):
            out = dict(shape=shape, arm=arm, idx=i, kernel=r.get("Kernel Name", "")[:48])
            for k, short in NCU_KEYS.items():
                try:
                    val = float(r[k].replace(",", "")) * SCALE.get(units.get(k, ""), 1)
                except (KeyError, ValueError):
                    continue
                out[short] = round(val, 2)
            if out.get("us") and out.get("read_mb"):
                out["tb_s"] = round(out["read_mb"] / out["us"], 2)
            rows.append(out)
    return rows


def main():
    root = Path(sys.argv[1])
    s = reduce(root)
    s["nsys"] = nsys_split(root)
    s["ncu"] = ncu_rows(root)
    (root / "summary.json").write_text(json.dumps(s, indent=1))
    print("## Read-bandwidth ceiling (GB/s)\n")
    sizes = sorted({r["mb"] for c in s["ceilings"].values() for r in c})
    print(table([{"card": k, **{f"{mb} MB": round(max(r["gbs"], r.get("torch_sum_gbs", 0)))
                               for r in c for mb in [r["mb"]]}} for k, c in sorted(s["ceilings"].items())],
                ["card", *[f"{mb} MB" for mb in sizes]]))
    print("\n## Expert block, µs (median of group medians, cold L2)\n")
    cols = ["shape", "tokens", "active", "router_us", "default_us", "best", "best_us", "fp8_us", "floor_us",
            "switch_gain", "kernel_headroom", "default_headroom", "colonels_speedup_same_card"]
    print(table(s["cells"], cols))
    hits = [c for c in s["cells"] if c["tokens"] <= 2 and c.get("kernel_headroom", 0) >= GATE]
    switch = [c for c in s["cells"] if c["tokens"] <= 2 and c.get("switch_gain", 0) >= GATE]
    print(f"\nGate ({GATE:.0%} of router + expert block at T<=2) cleared by a new-kernel headroom: "
          f"{[(c['shape'], c['tokens']) for c in hits] or 'none'}; by switching to an existing backend: "
          f"{[(c['shape'], c['tokens'], c['best']) for c in switch] or 'none'}")
    print("\n## All backends per cell, µs\n")
    for c in s["cells"]:
        print(f"- {c['shape']} T={c['tokens']}: " + ", ".join(f"{a} {us}" for a, us in c["times"].items()))
    if s["failed"]:
        print("\n## Failed numerical checks (excluded)\n")
        for k, v in s["failed"].items():
            print(f"- {k}: {', '.join(v)}")
    if s["nsys"]:
        print("\n## Timeline split (Nsight Systems, µs per replay)\n")
        print(table(s["nsys"], ["shape", "arm", "tokens", "kernels", "span_us", "fc1_us", "fc2_us",
                                "helpers_us", "gaps_us"]))
    if s["ncu"]:
        print("\n## Nsight Compute, kernels over 3 µs\n")
        big = [r for r in s["ncu"] if r.get("us", 0) > 3]
        print(table(big, ["shape", "arm", "idx", "kernel", "us", "read_mb", "tb_s", "dram_pct", "tensor_pct",
                          "long_sb_per_issue", "grid"]))


if __name__ == "__main__":
    main()
