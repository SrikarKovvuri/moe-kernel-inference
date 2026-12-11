"""Compact, reproducible report statistics from completed measurement artifacts."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def median(row, name, clock="event"):
    return row["timing"]["strategies"][name][clock]["median_ms"]


def span(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def family(data):
    groups = defaultdict(list)
    for row in data["rows"]:
        groups[(row["tokens"], row["workload"])].append(row)
    out = []
    for (tokens, name), rows in groups.items():
        pairs = [("grouped", "hybrid"), ("grouped", "fused"),
                 ("full_grouped", "prepared_grouped"), ("full_grouped", "ideal_precomputed_down_combine"),
                 ("down_gemv_unfused", "down_grouped"), ("down_combine_gemv_separate", "down_combine_fused"),
                 ("down_combine_grouped", "down_combine_hybrid"), ("original", "combine_n64")]
        ratios = {a + "_over_" + b: {clock: span([median(r, a, clock) / median(r, b, clock) for r in rows])
                                    for clock in ("event", "wall")}
                  for a, b in pairs if a in rows[0]["timing"]["strategies"] and b in rows[0]["timing"]["strategies"]}
        out.append({"tokens": tokens, "workload": name, "paired_trial_ratios": ratios,
                    "event_ms": {key: span([median(r, key) for r in rows]) for key in rows[0]["timing"]["strategies"]},
                    "wall_ms": {key: span([median(r, key, "wall") for r in rows]) for key in rows[0]["timing"]["strategies"]}})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=Path("investigation/raw_results"))
    p.add_argument("--output", type=Path, default=Path("investigation/reports/measurement-summary.json"))
    args = p.parse_args()
    output = {"units": "ms unless named otherwise", "ranges": "three trial medians; not confidence intervals"}
    for name in ("full", "stages", "ablations", "sensitivity", "graphs"):
        data = load(args.results_dir / f"controlled-{name}.json")
        if data["status"] != "complete":
            raise ValueError(f"Incomplete {name}")
        output[name] = family(data)
    correct = load(args.results_dir / "correctness-full.json")
    entries = [(row, key, value) for row in correct["rows"] for key, value in row["strategies"].items()]
    normal = [v["fp32_math"] for r, _, v in entries if r["input_scale"] == 1]
    output["correctness"] = {
        "cases": len(correct["rows"]), "variant_checks": len(entries),
        "standard_scale_max_abs": max(v["max_abs"] for v in normal),
        "standard_scale_max_mean_abs": max(v["mean_abs"] for v in normal),
        "standard_scale_max_relative_l2": max(v["relative_l2"] for v in normal),
        "standard_scale_min_cosine": min(v["cosine_similarity"] for v in normal),
        "nonfinite_variant_checks": sum(not v["fp32_math"]["finite"] for _, _, v in entries),
        "repeat_checked_variants": sum("repeated_bitwise_equal" in v for _, _, v in entries),
        "nonidentical_repeats": sum(not v["repeated_bitwise_equal"] for _, _, v in entries if "repeated_bitwise_equal" in v),
        "failed": [{"tokens": r["occupancy"]["tokens"], "workload": r["workload"], "scale": r["input_scale"],
                    "strategy": k, **v["fp32_math"]} for r, k, v in entries if not v["fp32_math"]["passed"]],
    }
    output["telemetry"] = {}
    for path in args.results_dir.glob("*.telemetry.csv"):
        with path.open() as stream:
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(stream)]
        stats = {}
        for key in rows[0]:
            if key in ("timestamp", "pstate"):
                continue
            values = []
            for row in rows:
                try:
                    values.append(float(row[key].split()[0]))
                except ValueError:
                    pass
            if values:
                stats[key] = span(values)
        output["telemetry"][path.name] = {"samples": len(rows), "numeric": stats}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
