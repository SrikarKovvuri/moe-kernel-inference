"""Validate raw confirmation, emit complete comparisons and one scientific figure."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from analysis_core import BASELINES, MODES, compare, evaluate, validate


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flattened(m, e, family, baseline, mode, clock, stats):
    row = {"M": m, "active_experts": e, "distinct_weight_mib": e * 4,
           "specialized": family, "baseline": baseline, "mode": mode, "clock": clock}
    for key in ("baseline_us", "specialized_us", "speedup"):
        row.update({f"{key}_{stat}": stats[key][stat] for stat in ("median", "min", "max")})
    row["baseline_per_seed_0_11_22"] = ";".join(stats["baseline_names"])
    return row


def telemetry_summary(path):
    data = []
    with path.open() as stream:
        for row in csv.DictReader(stream):
            parsed = {}
            for key, value in row.items():
                try:
                    parsed[key.strip()] = float(value.strip().split()[0])
                except (ValueError, IndexError):
                    parsed[key.strip()] = value.strip()
            data.append(parsed)
    active = [r for r in data if isinstance(r.get("utilization.gpu [%]"), float)
              and r["utilization.gpu [%]"] >= 50]
    summary = {"samples": len(data), "samples_utilization_ge_50pct": len(active),
               "filter_note": "Whole-run samples, including validation/warmups; not per-kernel telemetry"}
    for name, rows in (("all_samples", data), ("utilization_ge_50pct", active)):
        summary[name] = {}
        for key in ("temperature.gpu", "power.draw [W]", "clocks.current.sm [MHz]", "clocks.current.memory [MHz]"):
            values = [r[key] for r in rows if isinstance(r.get(key), float)]
            if values:
                summary[name][key] = {"min": min(values), "median": median(values), "max": max(values)}
    return summary


def summarize_reuse(path, output):
    data = json.loads(path.read_text())
    if data["status"] != "complete" or len(data["rows"]) != 24:
        raise ValueError("Matched-row diagnostic must have all 24 rows")
    output_rows = []
    for m in (2, 4):
        for e in (1, 8, 32, 64):
            rows = sorted((r for r in data["rows"] if r["tokens_per_expert"] == m and r["active_experts"] == e),
                          key=lambda r: r["seed"])
            if [r["seed"] for r in rows] != [0, 11, 22]:
                raise ValueError("Missing independent matched-row seed")
            for rm in (2, 4) if m == 4 else (2,):
                for mode, clock in (*MODES, ("graph", "wall")):
                    output_rows.append(flattened(m, e, f"rows_{rm}", "rows_1", mode, clock,
                                                 compare(rows, mode, clock, "rows_1", f"rows_{rm}")))
    write_csv(output, output_rows)


def plot(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, sharey=True, layout="constrained")
    for e, ax in zip((1, 8, 32, 64), axes.flat):
        rows = [r for r in cases if r["active_experts"] == e]
        for name, color, marker, label in (("graph_event", "#156b9a", "o", "Graph event"),
                                            ("eager_wall", "#b86f20", "s", "Eager wall")):
            xs = [r["tokens_per_expert"] for r in rows]
            ys = [r[name]["speedup"]["median"] for r in rows]
            low = [y - r[name]["speedup"]["min"] for y, r in zip(ys, rows)]
            high = [r[name]["speedup"]["max"] - y for y, r in zip(ys, rows)]
            ax.errorbar(xs, ys, yerr=[low, high], color=color, marker=marker, linewidth=1.3,
                        markersize=4, capsize=3, label=label)
        ax.axhline(1, color="#555555", linewidth=1)
        ax.axhline(1.05, color="#555555", linewidth=.8, linestyle=":", label="5% decision threshold")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
        ax.set_title(f"{e} active expert{'s' if e > 1 else ''} · {4 * e} MiB distinct weights")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.supxlabel("M: token assignments per expert")
    fig.supylabel("Fastest grouped/library baseline ÷ frozen specialized candidate")
    fig.suptitle("RTX 4060 Laptop · synthetic BF16 down projection\n"
                 "Median and range of three trials; within-row comparisons", fontsize=13)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--row-reuse", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    tuning = json.loads(args.tuning.read_text())
    confirmation = json.loads(args.confirmation.read_text())
    by_case = validate(confirmation, tuning)
    cases = [evaluate(rows) for _, rows in sorted(by_case.items())]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparisons, families, configs = [], [], []
    for (m, e), rows in sorted(by_case.items()):
        rows = sorted(rows, key=lambda r: r["seed"])
        frozen_family = rows[0]["best_specialized_family"]
        for mode, clock in (*MODES, ("graph", "wall")):
            for baseline in (*BASELINES, None):
                comparisons.append(flattened(m, e, frozen_family, baseline or "fastest_primary", mode, clock,
                                             compare(rows, mode, clock, baseline)))
            for candidate in ("fixed_dot", "independent_simt", "shared_simt"):
                if candidate not in rows[0][mode]["strategies"]:
                    continue
                for comparator in ("scheduled_dot", "independent_simt", "original_gemv_top1"):
                    families.append(flattened(m, e, candidate, comparator, mode, clock,
                                              compare(rows, mode, clock, comparator, candidate)))
    for row in tuning["rows"]:
        for family, entry in row["selected"].items():
            configs.append({"M": row["tokens_per_expert"], "active_experts": row["active_experts"],
                            "family": family, "config": json.dumps(entry["config"], sort_keys=True),
                            "tuning_graph_event_us": entry["tuning_graph_event_ms"] * 1000,
                            "frozen_specialized_choice": family == row["best_specialized_family"],
                            "resources": json.dumps(entry["resources"], sort_keys=True)})
    write_csv(args.output_dir / "baseline-comparisons.csv", comparisons)
    write_csv(args.output_dir / "family-comparisons.csv", families)
    write_csv(args.output_dir / "selected-configurations.csv", sorted(configs, key=lambda r: (r["M"], r["active_experts"], r["family"])))
    if args.row_reuse:
        summarize_reuse(args.row_reuse, args.output_dir / "matched-row-reuse.csv")
    result = {"kind": "registered_rule_decision", "threshold": 1.05, "confirmation_seeds": [0, 11, 22],
              "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (args.tuning, args.confirmation, args.row_reuse) if p is not None},
              "cases": cases, "eligible_pairs": [[r["tokens_per_expert"], r["active_experts"]]
                                                   for r in cases if r["dispatch_eligible"]],
              "telemetry": telemetry_summary(args.confirmation.with_suffix(".telemetry.csv"))}
    if args.row_reuse:
        result["row_reuse_telemetry"] = telemetry_summary(args.row_reuse.with_suffix(".telemetry.csv"))
    (args.output_dir / "decisions.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(cases, args.output_dir / "speedup-vs-occupancy.png")
    table = ["| M | Experts | Weight MiB | Grouped µs | Specialized µs | Speedup (trial range) | Graph winner |",
             "|---:|---:|---:|---:|---:|---:|---|"]
    for row in cases:
        graph = row["graph_event"]
        speed = graph["speedup"]
        winner = "specialized" if row["graph_win"] else ("grouped" if speed["max"] <= 1 / 1.05 else "unclear")
        fixed = "*" if (row["tokens_per_expert"], row["active_experts"]) in {(m, 64 // m) for m in (1, 2, 4, 8, 16)} else ""
        table.append(f"| {row['tokens_per_expert']}{fixed} | {row['active_experts']} | {row['distinct_weight_mib']:.0f} | "
                     f"{graph['baseline_us']['median']:.2f} | {graph['specialized_us']['median']:.2f} | "
                     f"{speed['median']:.3f}× ({speed['min']:.3f}–{speed['max']:.3f}) | {winner} |")
    (args.output_dir / "main-table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(cases), "eligible_pairs": result["eligible_pairs"],
                      "graph_wins": sum(r["graph_win"] for r in cases),
                      "eager_wins": sum(r["eager_win"] for r in cases)}, indent=2))


if __name__ == "__main__":
    main()
