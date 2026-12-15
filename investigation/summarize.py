"""Rebuild derived CSV, numerical summaries and publication-style figures from raw data."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytical import estimate

BASE = Path(__file__).resolve().parent
COLORS = {"grouped": "#355c7d", "hybrid": "#bd6c34", "fused": "#7a5195"}


def read(path):
    return json.loads(path.read_text())


def complete(name, results):
    data = read(results / name)
    if data["status"] != "complete":
        raise ValueError(f"Incomplete input: {name}")
    return data


def med(row, name, clock="event"):
    return row["timing"]["strategies"][name][clock]["median_ms"]


def save(fig, folder, name, caption):
    fig.text(.01, .01, caption, fontsize=8, va="bottom")
    fig.tight_layout(rect=[0, .06, 1, 1])
    fig.savefig(folder / (name + ".png"), dpi=160)
    fig.savefig(folder / (name + ".pdf"))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=BASE / "plots")
    p.add_argument("--results-dir", type=Path, default=BASE / "raw_results")
    p.add_argument("--profile", type=Path, default=BASE / "profiling/local-v2/profile.json")
    p.add_argument("--reports-dir", type=Path, default=BASE / "reports")
    args = p.parse_args()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    full = complete("controlled-full.json", args.results_dir)
    stages = complete("controlled-stages.json", args.results_dir)
    ablations = complete("controlled-ablations.json", args.results_dir)
    sensitivity = complete("controlled-sensitivity.json", args.results_dir)
    calibration = complete("calibration.json", args.results_dir)
    graphs = complete("controlled-graphs.json", args.results_dir)
    profile = read(args.profile)
    if profile["status"] != "complete":
        raise ValueError("Incomplete profiler artifact")
    reports = args.reports_dir
    reports.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    flat = []
    for row in full["rows"]:
        grouped[(row["tokens"], row["workload"])].append(row)
        for name in ("grouped", "hybrid", "fused"):
            flat.append({"tokens": row["tokens"], "workload": row["workload"], "seed": row["seed"],
                         "strategy": name, "event_median_ms": med(row, name),
                         "wall_median_ms": med(row, name, "wall"),
                         "event_speedup_vs_grouped": med(row, "grouped") / med(row, name),
                         "wall_speedup_vs_grouped": med(row, "grouped", "wall") / med(row, name, "wall"),
                         "singleton_assignment_fraction": row["occupancy"]["singleton_assignment_fraction"],
                         "max_occupancy": row["occupancy"]["max_occupancy"]})
    with (reports / "full-block-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    aggregates = []
    for (tokens, workload), rows in grouped.items():
        entry = {"tokens": tokens, "workload": workload, "trials": len(rows), "strategies": {}}
        for name in ("grouped", "hybrid", "fused"):
            entry["strategies"][name] = {}
            for clock in ("event", "wall"):
                ratios = [med(r, "grouped", clock) / med(r, name, clock) for r in rows]
                entry["strategies"][name][clock] = {
                    "median_of_trial_medians_ms": statistics.median(med(r, name, clock) for r in rows),
                    "median_speedup": statistics.median(ratios), "min_speedup": min(ratios),
                    "max_speedup": max(ratios), "trial_speedups": ratios}
        aggregates.append(entry)
    models = [{"tokens": r["tokens"], "workload": r["workload"], "seed": r["seed"],
               **estimate(r["occupancy"]["counts"], tokens=r["tokens"])} for r in full["rows"]]
    derived = {"full_block": aggregates, "analytical": models,
               "note": "Trial ranges are not confidence intervals. Three route/input/order seeds, shared weights."}
    cal = calibration["calibration"]["strategies"]
    bw = calibration["calibration_definitions"]["copy_logical_bytes"] / (cal["copy_256_MiB"]["event"]["median_ms"] * 1e6)
    rates = {kind: calibration["calibration_definitions"]["gemm_useful_flops"] / (cal[name]["event"]["median_ms"] * 1e9)
             for kind, name in [("fp32", "dense_fp32_gemm_4096"), ("bf16", "dense_bf16_gemm_4096")]}
    derived["empirical_references"] = {"copy_GB_per_second": bw, "dense_TFLOP_per_second": rates,
                                       "scope": "Measured envelopes; not theoretical peaks or hardware-counter roofline bounds"}
    derived["down_combine_cost_estimates"] = []
    for row in ablations["rows"]:
        model = estimate(row["occupancy"]["counts"], tokens=row["tokens"])
        for strategy, kind in [("grouped", "bf16"), ("fused", "fp32")]:
            memory_ms = model[strategy + "_down_combine_logical_bytes"] / (bw * 1e6)
            compute_ms = model["down_useful_flops"] / (rates[kind] * 1e9)
            derived["down_combine_cost_estimates"].append({
                "tokens": row["tokens"], "workload": row["workload"], "seed": row["seed"], "strategy": strategy,
                "logical_bytes_over_copy_rate_ms": memory_ms, "useful_flops_over_dense_rate_ms": compute_ms,
                "idealized_max_of_terms_ms": max(memory_ms, compute_ms),
                "measured_event_ms": med(row, "down_combine_" + strategy)})
    (reports / "derived.json").write_text(json.dumps(derived, indent=2) + "\n")
    caption = "RTX 4060 Laptop; BF16 OLMoE dimensions; eager; 20 warmups/100 samples per strategy per trial.\nSources: investigation/raw_results; bands/ranges span 3 seed trials, not confidence intervals."

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, clock in zip(axes, ("event", "wall")):
        for name in COLORS:
            keys = sorted(k for k in grouped if k[1] == "uniform")
            x = [k[0] for k in keys]
            values = [[med(r, name, clock) for r in grouped[k]] for k in keys]
            ax.plot(x, [statistics.median(v) for v in values], marker="o", color=COLORS[name], label=name)
            ax.fill_between(x, [min(v) for v in values], [max(v) for v in values], color=COLORS[name], alpha=.15)
        ax.set(xscale="log", yscale="log", xlabel="Tokens (count)", ylabel="Full expert-block latency (ms)", title=f"Uniform synthetic routes: {clock} timing")
        ax.legend()
    save(fig, folder, "full-block-latency", caption)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, workload in zip(axes.flat, ("uniform", "balanced", "skewed", "longtail")):
        for name in ("hybrid", "fused"):
            entries = sorted([e for e in aggregates if e["workload"] == workload], key=lambda e: e["tokens"])
            x = [e["tokens"] for e in entries]
            vals = [e["strategies"][name]["event"] for e in entries]
            ax.plot(x, [v["median_speedup"] for v in vals], marker=".", color=COLORS[name], label=name)
            ax.fill_between(x, [v["min_speedup"] for v in vals], [v["max_speedup"] for v in vals], alpha=.15, color=COLORS[name])
        ax.axhline(1, color="gray", linestyle="--")
        ax.set(xscale="log", xlabel="Tokens (count)", ylabel="Grouped / variant latency (x)", title=workload)
        ax.legend()
    save(fig, folder, "speedup", caption + "\nAbove 1 favors the variant; event medians.")

    chosen = [r for r in full["rows"] if r["seed"] == 0 and ((r["tokens"], r["workload"]) in
              [(8, "uniform"), (8, "balanced"), (8, "mix_32"), (512, "balanced")] or "routes/" in r["workload"])]
    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.imshow([r["occupancy"]["counts"] for r in chosen], aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(chosen)), [f"T={r['tokens']} {r['workload']}" for r in chosen], fontsize=8)
    ax.set(xlabel="Expert ID", ylabel="Workload", title="Expert occupancy: tokens assigned to each expert")
    fig.colorbar(im, ax=ax, label="Assignments per expert (count)")
    save(fig, folder, "expert-occupancy", "Source: controlled-full.json, seed 0. Real traces are layer-0 prefill only; all replay weights/inputs are synthetic.")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, tokens in zip(axes, (8, 32)):
        for name in ("hybrid", "fused"):
            for seed in (0, 11, 22):
                rows = sorted([r for r in full["rows"] if r["tokens"] == tokens and r["seed"] == seed and r["workload"].startswith("mix_")], key=lambda r: r["occupancy"]["singleton_assignment_fraction"])
                ax.plot([100 * r["occupancy"]["singleton_assignment_fraction"] for r in rows],
                        [med(r, "grouped") / med(r, name) for r in rows], color=COLORS[name], alpha=.55, marker=".", label=name if seed == 0 else None)
        ax.axhline(1, color="gray", linestyle="--")
        ax.set(xlabel="Assignments belonging to singleton experts (%)", ylabel="Grouped / variant event latency (x)", title=f"Fixed {tokens * 8} assignments (T={tokens})")
        ax.legend()
    save(fig, folder, "singleton-prevalence", caption + "\nActive-expert count/unique weight footprint also change; this does not isolate fragmentation alone.")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, pair in zip(axes, [(1, "uniform"), (8, "mix_32"), (512, "balanced")]):
        rows = [r for r in stages["rows"] if (r["tokens"], r["workload"]) == pair]
        for index, strategy in enumerate(COLORS):
            names = ["metadata_pack_and_tiles", "gate_up_activation",
                     "down_grouped" if strategy == "grouped" else "down_heavy",
                     "combine_" + strategy, "full_" + strategy]
            values = [statistics.median(med(r, n) for r in rows) for n in names]
            if strategy == "fused":
                values[2] = 0
            ax.bar(np.arange(5) + (index - 1) * .25, values, width=.25, label=strategy, color=COLORS[strategy])
        ax.set_xticks(range(5), ["metadata", "gate/up", "down", "combine", "full"], rotation=35)
        ax.set(ylabel="Event latency (ms)", xlabel="Isolated stage / full block", title=f"T={pair[0]} {pair[1]}")
        ax.legend(fontsize=8)
    save(fig, folder, "stage-breakdown", caption + "\nIndependent stage timings, not additive. Fused direct down is inside combine; uniform fusion has no down launch.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    arows = [r for r in ablations["rows"] if r["seed"] == 0]
    labels = [f"{r['tokens']} / {r['workload']}" for r in arows]
    for j, name in enumerate(("down_grouped", "down_gemv_unfused")):
        axes[0].bar(np.arange(len(arows)) + j * .35, [med(r, name) for r in arows], width=.35, label=name)
    axes[0].set_xticks(np.arange(len(arows)) + .175, labels, rotation=55, ha="right")
    axes[0].set(ylabel="Isolated down latency (ms)", xlabel="Tokens / route distribution", yscale="log", title="Same hidden inputs: grouped GEMM vs scalar GEMV")
    axes[0].legend(fontsize=8)
    ratios = [med(r, "down_combine_gemv_separate") / med(r, "down_combine_fused") for r in arows]
    axes[1].bar(range(len(arows)), ratios, color=COLORS["fused"])
    axes[1].axhline(1, color="gray", linestyle="--")
    axes[1].set_xticks(range(len(arows)), labels, rotation=55, ha="right")
    axes[1].set(ylabel="Separate / fused latency (x)", xlabel="Tokens / route distribution", title="Incremental fusion benefit with the same GEMV algorithm")
    save(fig, folder, "gemv-and-fusion-ablation", caption + "\nSeed 0; all output buffers preallocated; above 1 on right favors fusion. Full trial results retained in JSON.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    srows = [r for r in stages["rows"] if r["seed"] == 0]
    labels = [f"{r['tokens']} / {r['workload']}" for r in srows]
    for j, name in enumerate(("full_grouped", "prepared_grouped")):
        axes[0].bar(np.arange(len(srows)) + j * .35, [med(r, name) for r in srows], width=.35, label=name)
    axes[0].set_xticks(np.arange(len(srows)) + .175, labels, rotation=55, ha="right")
    axes[0].set(ylabel="Expert-block event latency (ms)", xlabel="Tokens / route distribution", title="Dynamic vs precomputed metadata")
    axes[0].legend(fontsize=8)
    sen = sensitivity["rows"][0]
    names = list(sen["timing"]["strategies"])
    axes[1].bar(range(len(names)), [med(sen, n) for n in names], color=COLORS["hybrid"])
    axes[1].set_xticks(range(len(names)), names, rotation=55, ha="right")
    axes[1].set(ylabel="Hybrid combine event latency (ms)", xlabel="One parameter changed", title="Limited sensitivity: T=8, all singletons, seed 0")
    save(fig, folder, "metadata-and-sensitivity", caption + "\nSensitivity is diagnostic only; defaults remain unchanged.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    rows = sorted([r for r in models if r["seed"] == 0 and r["workload"] == "uniform"], key=lambda r: r["tokens"])
    for name in COLORS:
        axes[0].plot([r["tokens"] for r in rows], [r[name + "_down_logical_weight_bytes"] / 2**30 for r in rows], label=name, color=COLORS[name], marker=".")
    axes[0].set(xscale="log", yscale="log", xlabel="Tokens (count)", ylabel="Logical down-weight reads (GiB)", title="Analytical weight reuse; not measured DRAM traffic")
    axes[0].legend()
    cal = calibration["calibration"]["strategies"]
    bw = calibration["calibration_definitions"]["copy_logical_bytes"] / (cal["copy_256_MiB"]["event"]["median_ms"] * 1e6)
    for j, name in enumerate(("down_grouped", "down_gemv_unfused")):
        kind = "grouped" if name == "down_grouped" else "fused"
        rates = [estimate(r["occupancy"]["counts"], tokens=r["tokens"])[kind + "_down_logical_weight_bytes"] / (med(r, name) * 1e6) for r in arows]
        axes[1].bar(np.arange(len(arows)) + j * .35, rates, width=.35, label=name)
    axes[1].axhline(bw, linestyle="--", color="gray", label="256 MiB copy reference")
    axes[1].set_xticks(np.arange(len(arows)) + .175, labels[:len(arows)], rotation=55, ha="right")
    axes[1].set(ylabel="Logical weight bytes / event time (GB/s)", xlabel="Tokens / distribution", title="Effective logical rate, not hardware bandwidth")
    axes[1].legend(fontsize=7)
    save(fig, folder, "logical-traffic-and-bandwidth", "Analytical source-level traffic and measured isolated latency; RTX 4060 Laptop.\nCache reuse can make logical rates exceed off-chip bandwidth. No DRAM counters were available.")

    fig, ax = plt.subplots(figsize=(8, 5))
    intensity = np.logspace(-2, 3, 200)
    for kind, name in [("FP32", "dense_fp32_gemm_4096"), ("BF16", "dense_bf16_gemm_4096")]:
        rate = calibration["calibration_definitions"]["gemm_useful_flops"] / (cal[name]["event"]["median_ms"] * 1e9)
        ax.plot(intensity, np.minimum(intensity * bw / 1000, rate), label=f"{kind} empirical reference envelope")
    for row in arows:
        model = estimate(row["occupancy"]["counts"], tokens=row["tokens"])
        for kind, name in [("grouped", "down_combine_grouped"), ("fused", "down_combine_fused")]:
            x = model[kind + "_down_combine_logical_intensity_flops_per_byte"]
            y = model["down_useful_flops"] / (med(row, name) * 1e9)
            ax.scatter(x, y, color=COLORS[kind], marker="o" if kind == "grouped" else "x")
    ax.set(xscale="log", yscale="log", xlabel="Useful FLOPs / modeled logical bytes (FLOP/B)", ylabel="Useful down FLOPs / down+combine time (TFLOP/s)", title="Empirical cost envelope with logical traffic")
    ax.legend(fontsize=8)
    save(fig, folder, "empirical-roofline", "Blue circles: grouped; purple crosses: fused; seed 0. Not a hardware-counter roofline.\nReference roofs are measured dense GEMM/copy rates, not theoretical GPU peaks; cache effects and launches are not modeled.")

    fig, axes = plt.subplots(3, 1, figsize=(12, 7))
    for ax, pair in zip(axes, [(1, "balanced"), (8, "mix_32"), (512, "balanced")]):
        for y, strategy in enumerate(COLORS):
            row = next(r for r in profile["rows"] if (r["tokens"], r["workload"], r["strategy"]) == (*pair, strategy))
            n = int(row["timeline"]["kernels_per_call"])
            kernels = row["timeline"]["kernels"][n:2*n]
            origin = kernels[0]["ts"]
            for kernel in kernels:
                name = kernel["name"]
                color = "#aaaaaa"
                if "_gate_up" in name:
                    color = "#355c7d"
                elif "_down" in name:
                    color = "#bd6c34"
                elif "_combine" in name:
                    color = "#7a5195"
                ax.broken_barh([((kernel["ts"] - origin) / 1000, kernel["dur"] / 1000)], (y - .3, .6), facecolors=color)
        ax.set_yticks(range(3), list(COLORS))
        ax.set(xlabel="Time since first kernel in second profiled call (ms)", ylabel="Strategy", title=f"CUDA timeline: T={pair[0]} {pair[1]}")
    save(fig, folder, "cuda-timeline", "PyTorch/CUPTI profiler, second call of three; overhead affects absolute time.\nGray: metadata; blue: gate/up/activation; orange: down GEMM; purple: combine/direct down. Whitespace: gaps, not proven SM stalls.")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    labels = [f"T={r['tokens']} {r['workload']} {r['strategy']}" for r in profile["rows"]]
    ax.bar(range(len(labels)), [100 * r["timeline"]["serial_stream_busy_fraction"] for r in profile["rows"]], color="#355c7d")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set(ylabel="Kernel-duration sum / timeline span (%)", xlabel="Profiled workload and strategy", title="Observed stream activity, not SM occupancy")
    save(fig, folder, "timeline-activity", "Source: nine PyTorch CUDA traces; profiler overhead and host gaps affect this fraction.\nNo achieved-warp-occupancy, Tensor Core utilization or memory-stall counters were collected.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, source, title in zip(axes, (ablations, graphs), ("Eager launches", "CUDA Graph: four calls per replay")):
        rows = [r for r in source["rows"] if r["seed"] == 0]
        labels = [f"{r['tokens']} / {r['workload']}" for r in rows]
        for j, name in enumerate(("down_combine_grouped", "down_combine_hybrid", "down_combine_fused")):
            ax.bar(np.arange(len(rows)) + j * .25, [med(r, name) for r in rows], width=.25,
                   color=COLORS[name.removeprefix("down_combine_")], label=name.removeprefix("down_combine_"))
        ax.set_xticks(np.arange(len(rows)) + .25, labels, rotation=55, ha="right")
        ax.set(yscale="log", xlabel="Tokens / route distribution", ylabel="Down + combine event latency per call (ms)", title=title)
        ax.legend(fontsize=8)
    save(fig, folder, "graph-controls", "Fixed resident tensors and preallocated outputs; seed 0. No metadata or gate/up in either panel.\nGraphs reduce host submission gaps and may change cache residency; these are diagnostic kernel comparisons, not serving latency.")

    with (args.results_dir / "controlled-full.telemetry.csv").open() as stream:
        samples = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(stream)]
    times = [datetime.strptime(r["timestamp"], "%Y/%m/%d %H:%M:%S.%f") for r in samples]
    seconds = [(t - times[0]).total_seconds() for t in times]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for column, label in [("clocks.current.sm [MHz]", "SM"), ("clocks.current.memory [MHz]", "memory")]:
        axes[0].plot(seconds, [float(r[column].split()[0]) for r in samples], label=label)
    axes[0].set(ylabel="Clock (MHz)", title="Full randomized sweep: sampled local GPU conditions")
    axes[0].legend()
    for column, label in [("utilization.gpu [%]", "device active"), ("utilization.memory [%]", "memory active")]:
        axes[1].plot(seconds, [float(r[column].split()[0]) for r in samples], label=label, alpha=.7)
    axes[1].set(ylabel="Sampled activity (%)")
    axes[1].legend()
    axes[2].plot(seconds, [float(r["power.draw [W]"].split()[0]) for r in samples], label="power (W)")
    axes[2].plot(seconds, [float(r["temperature.gpu"].split()[0]) for r in samples], label="temperature (degrees C)")
    axes[2].set(xlabel="Elapsed host telemetry time (s)", ylabel="W / degrees C")
    axes[2].legend()
    save(fig, folder, "gpu-telemetry", "Source: controlled-full.telemetry.csv; actual irregular timestamps retained. Clocks were not locked.\nDevice activity is not achieved SM occupancy or FLOP utilization; samples include checks and host work between timed cases.")
    print(f"Wrote derived data and {len(list(folder.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
