"""Reduce run 2 (FlashInfer 0.7.8rc3 arms on independent H100s) into tables.

python -m h100_profiling.analyze_run2 h100_profiling/results/run2 > h100_profiling/results/run2/summary.md

Every speedup is same-card and same-process: arms share paired, shuffled rounds with
an L2 flush before each sample (Srikar's protocol). Per group, speedup is the ratio
of median times; acceptance is >= 1.05x on both clocks in every group.
"""

import csv
import gzip
import json
import random
import re
import statistics
import sys
from pathlib import Path

from .analyze import bandwidth, table
from .shapes import SHAPES

ACCEPT = 1.05
PAIRS = (
    ("frost", "cutedsl"),
    ("colonels", "cutedsl"),
    ("frost", "colonels"),
    ("colonels_tc", "colonels"),
    ("frost", "colonels_tc"),
    ("colonels_gemv", "colonels_tc"),
    ("colonels", "colonels_copy"),
    ("cutedsl_fused_finalize", "cutedsl"),
    ("cutedsl", "triton_shipped"),
)


def med(xs):
    return statistics.median(xs)


def uuid(manifest):
    m = re.search(r"GPU-[0-9a-f]{8}", manifest.get("smi", ""))
    return m.group(0) if m else "?"


def load(root):
    cards = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("fi-")):
        if not (d / "manifest.json").exists():
            continue
        card = dict(name=d.name, manifest=json.loads((d / "manifest.json").read_text()), shapes={})
        card["uuid"] = uuid(card["manifest"])
        if (d / "ceiling.json").exists():
            card["ceiling"] = json.loads((d / "ceiling.json").read_text())
        for f in sorted(d.glob("*.json.gz")):
            if f.name.startswith("tuning_"):
                continue
            s = json.load(gzip.open(f))
            card["shapes"][s["shape"]["name"]] = s
        cards[d.name] = card
    return cards


def resolve(samples, arm, other):
    """Same-batch keys for a pair. DeepSeek-V3 runs Frost in a second batch beside
    its own CuTeDSL (``cutedsl#b1``); a Frost/Colonels pair there is not same-batch."""
    if arm in samples and other in samples:
        return arm, other
    if arm in samples and f"{other}#b1" in samples:
        return arm, f"{other}#b1"
    if other in samples and f"{arm}#b1" in samples:
        return f"{arm}#b1", other
    return None


def group_speedups(base, cand, clock):
    return [med(b[clock]) / med(c[clock]) for b, c in zip(base, cand)]


def boot(base, cand, clock, n=400, seed=0):
    """95% interval of the median-of-groups speedup, resampling rounds within groups."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        per = []
        for b, c in zip(base, cand):
            idx = [rng.randrange(len(b[clock])) for _ in b[clock]]
            per.append(med([b[clock][i] for i in idx]) / med([c[clock][i] for i in idx]))
        vals.append(med(per))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def compare(samples, arm, base_arm, ci=False):
    keys = resolve(samples, arm, base_arm)
    if not keys:
        return None
    a, b = samples[keys[0]], samples[keys[1]]
    ev, wa = group_speedups(b, a, "event"), group_speedups(b, a, "wall")
    out = dict(
        event=round(med(ev), 4), wall=round(med(wa), 4),
        min_event=round(min(ev), 4), min_wall=round(min(wa), 4),
        groups=len(ev), accept=bool(min(ev) >= ACCEPT and min(wa) >= ACCEPT),
        reverse_accept=bool(max(ev) <= 1 / ACCEPT and max(wa) <= 1 / ACCEPT),
    )
    if ci:
        out["event_ci"] = [round(x, 4) for x in boot(b, a, "event")]
    return out


def times(samples):
    return {a: med([med(g["event"]) for g in v]) for a, v in samples.items()}


def floor_us(card, shape, active):
    ceiling = card.get("ceiling")
    if not ceiling:
        return None
    nbytes = active * shape.expert_bytes
    return nbytes / (bandwidth(ceiling, nbytes) * 1e3)


def reduce(root):
    cards = load(root)
    out = dict(cards={}, uniform=[], pairs=[], real=[], overlap=[], determinism=[], numerics=[],
               tactics=[], errors=[])
    for cname, card in cards.items():
        out["cards"][cname] = dict(uuid=card["uuid"], packages=card["manifest"].get("packages"),
                                   device=card["manifest"].get("device"))
        for sname, s in card["shapes"].items():
            shape = SHAPES[sname]
            for t, row in sorted(s["tokens"].items(), key=lambda kv: int(kv[0])):
                t = int(t)
                for arm, err in row.get("warm_errors", {}).items():
                    out["errors"].append(dict(card=cname, shape=sname, tokens=t, arm=arm, error=err[:160]))
                samples = row.get("samples", {})
                if samples:
                    active = statistics.mean(row["active_experts"])
                    fl = floor_us(card, shape, active)
                    us = times(samples)
                    out["uniform"].append(dict(card=cname, shape=sname, tokens=t, active=round(active, 1),
                                               floor_us=round(fl, 2) if fl else None,
                                               us={a: round(v, 2) for a, v in us.items()}))
                    for arm, base in PAIRS:
                        c = compare(samples, arm, base, ci=True)
                        if c:
                            out["pairs"].append(dict(card=cname, shape=sname, tokens=t, arm=arm, base=base, **c))
                for arm, c in row.get("checks", {}).items():
                    out["numerics"].append(dict(card=cname, shape=sname, tokens=t, scenario="uniform", arm=arm,
                                                rel_l2=c["rel_l2"], passed=c["passed"]))
                for arm, d in row.get("determinism", {}).items():
                    out["determinism"].append(dict(card=cname, shape=sname, tokens=t, arm=arm, **d))
                for b, tac in row.get("tactics", {}).items():
                    for arm, w in tac.items():
                        if arm != "autotuner":
                            out["tactics"].append(dict(card=cname, shape=sname, tokens=t, arm=arm, batch=b,
                                                       winners=w))
                for b, real in row.get("real", {}).items():
                    for gi, (gname, g) in enumerate(real["groups"].items()):
                        smp = {a: [v[gi]] for a, v in real["samples"].items()}
                        rec = dict(card=cname, shape=sname, tokens=t, group=gname,
                                   active=round(statistics.mean(g["active"]), 1),
                                   us={a: round(med(v[0]["event"]), 2) for a, v in smp.items()})
                        for arm, base in PAIRS[:5]:
                            c = compare(smp, arm, base)
                            if c:
                                rec[f"{arm}/{base}"] = c["event"]
                                rec[f"{arm}/{base}_wall"] = c["wall"]
                        out["real"].append(rec)
                        for arm, c in g["checks"].items():
                            out["numerics"].append(dict(card=cname, shape=sname, tokens=t, scenario=f"real-{gname}",
                                                        arm=arm, rel_l2=c["rel_l2"], passed=c["passed"]))
                for b, ov in row.get("overlap", {}).items():
                    for d, rec in ov.items():
                        d = int(d)
                        fl = floor_us(card, shape, d)
                        out["overlap"].append(dict(
                            card=cname, shape=sname, tokens=t, distinct=d, routes=t * shape.top_k,
                            floor_us=round(fl, 2) if fl else None,
                            us={a: round(med(v["event"]), 2) for a, v in rec["samples"].items()}))
                        for arm, c in rec["checks"].items():
                            out["numerics"].append(dict(card=cname, shape=sname, tokens=t, scenario=f"overlap-{d}",
                                                        arm=arm, rel_l2=c["rel_l2"], passed=c["passed"]))
    return out


def replication(pairs):
    """Across cards: speedup range and how many cards accept, per pair and cell."""
    cells = {}
    for p in pairs:
        cells.setdefault((p["shape"], p["tokens"], p["arm"], p["base"]), []).append(p)
    rows = []
    for (shape, t, arm, base), ps in cells.items():
        ev = [p["event"] for p in ps]
        rows.append(dict(shape=shape, tokens=t, pair=f"{arm} vs {base}", cards=len(ps),
                         event_med=round(med(ev), 3), event_min=round(min(ev), 3), event_max=round(max(ev), 3),
                         wall_med=round(med([p["wall"] for p in ps]), 3),
                         accept=f"{sum(p['accept'] for p in ps)}/{len(ps)}",
                         reverse=f"{sum(p['reverse_accept'] for p in ps)}/{len(ps)}"))
    order = {s: i for i, s in enumerate(SHAPES)}
    return sorted(rows, key=lambda r: (r["pair"], order[r["shape"]], r["tokens"]))


def absolute(uniform):
    cells = {}
    for u in uniform:
        cells.setdefault((u["shape"], u["tokens"]), []).append(u)
    rows = []
    order = {s: i for i, s in enumerate(SHAPES)}
    for (shape, t), us in sorted(cells.items(), key=lambda kv: (order[kv[0][0]], kv[0][1])):
        arms = sorted({a for u in us for a in u["us"]})
        r = dict(shape=shape, tokens=t, cards=len(us), active=us[0]["active"],
                 floor=round(med([u["floor_us"] for u in us if u["floor_us"]]), 1) if any(u["floor_us"] for u in us) else "")
        for a in arms:
            vals = [u["us"][a] for u in us if a in u["us"]]
            r[a] = round(med(vals), 1)
        rows.append(r)
    return rows


def ncu_rows(root):
    rows = []
    for f in sorted(root.glob("trace-*/ncu_*.csv")):
        lines = [ln for ln in f.open() if ln.startswith('"')]
        recs = list(csv.DictReader(lines))
        if len(recs) < 2:
            continue
        units, recs = recs[0], recs[1:]
        shape, arm = f.stem.removeprefix("ncu_").split("_", 1)
        nvtx_col = next((k for k in recs[0] if k.startswith("thread Domain:Push/Pop_Range")), None)
        for i, r in enumerate(recs):
            label = r.get(nvtx_col, "") if nvtx_col else ""
            m = re.search(r"\|([0-9@]+)", label)
            row = dict(shape=shape, arm=arm, case=m.group(1) if m else "", idx=i,
                       kernel=r.get("Kernel Name", "")[:40])
            for k, short in (("gpu__time_duration.sum", "us"), ("dram__bytes.sum.per_second", "dram_tbs"),
                             ("lts__t_sectors_lookup_miss.sum", "l2_miss_sectors"),
                             ("lts__t_sector_hit_rate.pct", "l2_hit"),
                             ("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active", "tensor_pct"),
                             ("launch__grid_size", "grid")):
                try:
                    v = float(r[k].replace(",", ""))
                except (KeyError, ValueError):
                    continue
                unit = units.get(k, "")
                v *= {"nsecond": 1e-3, "usecond": 1, "msecond": 1e3, "Gbyte/s": 1e-3, "Tbyte/s": 1,
                      "Mbyte/s": 1e-6}.get(unit, 1)
                row[short] = round(v, 3)
            if "us" in row and "dram_tbs" in row:
                row["dram_mb"] = round(row["us"] * row["dram_tbs"], 1)
            if "l2_miss_sectors" in row:
                row["l2_miss_mb"] = round(row.pop("l2_miss_sectors") * 32 / 1e6, 1)
            rows.append(row)
    return rows


def nsys_rows(root):
    rows = []
    for f in sorted(root.glob("trace-*/nsys_*.json")):
        if f.name.endswith("_notes.json"):
            continue
        for r in json.loads(f.read_text()):
            rows.append(dict(shape=f.stem.removeprefix("nsys_"), arm=r["arm"], tokens=r["tokens"],
                             kernels=r["kernels"], span_us=round(r["span_us"], 2), busy_us=round(r["busy_us"], 2),
                             gap_us=round(r["gap_us"], 2),
                             top=", ".join(f"{k['name'][:28]} {k['us']:.1f}" for k in
                                           sorted(r["per_kernel"], key=lambda k: -k["us"])[:3])))
    return rows


def main():
    root = Path(sys.argv[1])
    s = reduce(root)
    s["replication"] = replication(s["pairs"])
    s["absolute"] = absolute(s["uniform"])
    s["ncu"] = ncu_rows(root)
    s["nsys"] = nsys_rows(root)
    (root / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    print("## Cards\n")
    print(table([dict(job=k, **v) for k, v in s["cards"].items()], ["job", "uuid", "device"]))
    print("\n## Expert block, µs (median across cards of the median of group medians)\n")
    arms = ["triton_shipped", "cutedsl", "cutedsl_fused_finalize", "colonels", "colonels_copy", "colonels_gemv",
            "colonels_tc", "frost", "cutedsl#b1"]
    print(table(s["absolute"], ["shape", "tokens", "cards", "active", "floor", *arms]))
    print(f"\n## Same-card speedups across cards (accept = >= {ACCEPT}x both clocks in every group)\n")
    print(table(s["replication"], ["pair", "shape", "tokens", "cards", "event_med", "event_min", "event_max",
                                   "wall_med", "accept", "reverse"]))
    if s["real"]:
        print("\n## Real Qwen3.5 routing (per held-out group; step1 = high-overlap stress)\n")
        cols = ["card", "tokens", "group", "active", "frost/cutedsl", "colonels/cutedsl", "frost/colonels",
                "colonels_tc/colonels", "frost/colonels_tc"]
        print(table(s["real"], cols))
    if s["overlap"]:
        print("\n## Controlled expert sharing (µs, median over rounds)\n")
        rows = [dict(o, **{a: v for a, v in o["us"].items()}) for o in s["overlap"]]
        print(table(rows, ["card", "shape", "tokens", "distinct", "routes", "floor_us", *arms]))
    print("\n## Determinism (identical outputs over repeated replays of one input)\n")
    det = {}
    for d in s["determinism"]:
        k = d["arm"]
        det.setdefault(k, [0, 0, 0.0])
        det[k][0] += d["identical"]
        det[k][1] += d["n"]
        det[k][2] = max(det[k][2], d["max_abs_diff"])
    print(table([dict(arm=k, identical=f"{v[0]}/{v[1]}", max_abs_diff=v[2]) for k, v in det.items()],
                ["arm", "identical", "max_abs_diff"]))
    print("\n## FP32-reference error (relative L2), max over cards and scenarios\n")
    err = {}
    for n in s["numerics"]:
        k = (n["arm"].split("#")[0], n["shape"])
        e = err.setdefault(k, dict(arm=k[0], shape=k[1], max_rel_l2=0.0, failed=0))
        e["max_rel_l2"] = round(max(e["max_rel_l2"], n["rel_l2"]), 4)
        e["failed"] += not n["passed"]
    print(table(sorted(err.values(), key=lambda e: (e["arm"], e["shape"])), ["arm", "shape", "max_rel_l2", "failed"]))
    if s["errors"]:
        print("\n## Unsupported or failed arms\n")
        seen = set()
        for e in s["errors"]:
            k = (e["shape"], e["tokens"], e["arm"])
            if k not in seen:
                seen.add(k)
                print(f"- {e['shape']} T={e['tokens']} {e['arm']}: {e['error']}")
    if s["nsys"]:
        print("\n## Nsight Systems (µs per replay)\n")
        print(table(s["nsys"], ["shape", "arm", "tokens", "kernels", "span_us", "busy_us", "gap_us", "top"]))
    if s["ncu"]:
        print("\n## Nsight Compute\n")
        print("Profiled eagerly under Nsight Compute (cold caches, boost clocks): durations run above the\n"
              "graph-replay timings; use them for bytes and rates, not latency.\n")
        print(table([r for r in s["ncu"] if r.get("us", 0) > 3],
                    ["shape", "arm", "case", "kernel", "us", "dram_mb", "l2_miss_mb", "dram_tbs", "l2_hit",
                     "tensor_pct", "grid"]))


if __name__ == "__main__":
    main()
