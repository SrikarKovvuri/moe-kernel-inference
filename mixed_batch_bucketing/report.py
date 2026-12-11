"""Rebuild the mixed-batch report, verify the frozen comparison and export trial-level data."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import median

from evidence import ARMS, CLOCKS, audit_runs, clock_metrics, sha, telemetry_stats


def describe(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def aggregate(trials):
    return {key: describe([trial[key] for trial in trials]) for key in trials[0]}


def name_of(case):
    if case["provenance"]["kind"] == "first-layer prefill":
        return case["provenance"]["capture"]["prompt_name"].replace("wikitext-line-", "WikiText ")
    return {"requested": "Requested mix", "wider": "Wider mix", "homogeneous": "Homogeneous control"}[case["name"]]


def span(stats, digits=3):
    return f"{stats['min']:.{digits}f}–{stats['max']:.{digits}f}"


def link(path, folder):
    return Path(os.path.relpath(path, folder)).as_posix()


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(evaluation):
    cases = {w["name"]: w for w in evaluation["workloads"]}
    grouped = defaultdict(list)
    trial_export = []
    for row in evaluation["rows"]:
        grouped[row["workload"]].append(row)
        for clock in CLOCKS:
            times = clock_metrics(row["timing"], clock)
            trial_export.append({"workload": row["workload"], "seed": row["seed"], "clock": clock,
                                 **{key + "_us" if key in ARMS else key: value for key, value in times.items()}})
    result = []
    for name, case in cases.items():
        rows = grouped[name]
        entry = {"name": name, "label": name_of(case), "active": case["active_experts"], "buckets": case["nonempty_buckets"],
                 "tokens": case["tokens"], "assignments": case["assignments"], "mixed": case["nonempty_buckets"] > 1,
                 "identical_configs": rows[0]["bc_configs_identical_buckets"], "descriptor_bytes": rows[0]["descriptor_bytes"]}
        for clock in CLOCKS:
            entry[clock] = aggregate([clock_metrics(r["timing"], clock) for r in rows])
            entry[clock + "_qualifies"] = entry[clock]["A/C"]["min"] >= 1.05
        entry["practical_win"] = entry["wall_qualifies"] and entry["event_qualifies"]
        entry["metadata_wall_us"] = {key: describe([1000 * r["separate_descriptor_construction"]["strategies"][key]
                                                    ["wall"]["median_ms"] for r in rows]) for key in ARMS}
        result.append(entry)
    return result, trial_export


def config_export(workloads, frozen):
    configs = frozen["configs"]
    rows = []
    for w in workloads:
        a = frozen["whole_batch"][w["name"]]["config_id"]
        for m, e in sorted((int(m), e) for m, e in w["histogram_count_to_experts"].items() if int(m) > 0):
            key = f"{m}x{e}"
            choice = frozen["buckets"][key]
            c = choice["config_id"]
            row = {"workload": w["name"], "tokens_per_expert": m, "experts_in_bucket": e,
                   "expert_ids_in_order": " ".join(str(i) for i, n in enumerate(w["counts_by_expert"]) if n == m),
                   "A_and_B_config": a, "C_config": c, "same_as_A": c == a,
                   "previous_exact_shape_config": choice["previous_exact_shape_config_id"]}
            for label, cfg_id in (("A_and_B", a), ("C", c)):
                row.update({f"{label}_{key}": value for key, value in configs[cfg_id].items()})
            rows.append(row)
    return rows


def make_report(cases, evaluation, audit, conditions, files, folder):
    text = ["# Does bucketing a mixed MoE batch help on the RTX 4060 Laptop?", "",
            "| Workload | Active experts | Buckets / launches A,B,C | A time (µs) | B time (µs) | C time (µs) | A/C speedup | Trial range |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for case in cases:
        n = case["buckets"]
        w = case["wall"]
        text.append(f"| {case['label']} | {case['active']} | {n} / 1,{n},{n} | {w['A']['median']:,.1f} | "
                    f"{w['B']['median']:,.1f} | {w['C']['median']:,.1f} | {w['A/C']['median']:.3f}× | {span(w['A/C'])} |")
    text += ["", "Synchronized wall time per complete batch. Each latency is the median of three trial medians. "
             "A/C is the median of the three within-trial ratios, followed by their full range. "
             "Each technical, narrative, structured and WikiText row replays a **first-layer prefill** route. "
             "Their weights and activations are synthetic.", "",
             "A uses one tuned grouped GEMM. B splits the same logical row tiles across exact-count buckets using A’s tile. "
             "C uses B’s bucket order and selects a tile for each (tokens per expert, experts in bucket) pair.", "",
             "## Where the time went", "",
             "| Workload | GPU A / B / C (µs) | GPU A/C (trial range) | Split cost B−A (µs) | Recovered B−C (µs) | Net A−C (µs) | B=C configs |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for case in cases:
        g, w = case["event"], case["wall"]
        tri = " / ".join(f"{g[key]['median']:,.1f}" for key in ARMS)
        text.append(f"| {case['label']} | {tri} | {g['A/C']['median']:.3f}× ({span(g['A/C'])}) | "
                    f"{w['B-A_us']['median']:+.1f} | {w['B-C_us']['median']:+.1f} | {w['A-C_us']['median']:+.1f} | "
                    f"{case['identical_configs']}/{case['buckets']} |")
    text += ["", "GPU columns use elapsed CUDA events enclosing every launch. Differences in microseconds use "
             "within-trial wall medians. Positive split cost means B took longer. Positive recovery means C bought back time. "
             "Positive net means C finished sooner than A. Each difference is summarized independently. "
             "[Per-trial timings, ratios and margins](trials.csv) · [Every selected tile, warp count and expert list](configurations.csv).", ""]
    same = [r["label"] for r in cases if r["identical_configs"] == r["buckets"]]
    if same == ["Homogeneous control"]:
        text.append("The homogeneous control was the only workload where B and C chose identical configurations for every bucket.")
    else:
        text.append("B and C used identical configurations throughout " + ", ".join(same) + ".")
    control = next(r for r in cases if not r["mixed"])
    text += [f"The homogeneous control reused the same callable and schedule pointer for all arms. Its A/B ranges were "
             f"{span(control['wall']['A/B'])}× on the wall clock and {span(control['event']['A/B'])}× on the GPU clock."]
    diagnostics = [r for r in evaluation["rows"] if "identical_call_diagnostic" in r]
    for row in diagnostics:
        text.append(f"Control seed {row['seed']} triggered a follow-up with 240 paired rounds of the identical call. "
                    f"The repeat measured A/B {row['diagnostic_A_over_B']['wall']:.3f}× wall and "
                    f"{row['diagnostic_A_over_B']['event']:.3f}× GPU. The initial sample remains in the table.")
    meta = next(r for r in cases if r["name"] == "requested")
    text += ["", "## Measurement conditions", "",
             "All arms call the existing general Triton grouped dot with BF16 [M,1024] × [1024,2048] operands, "
             "FP32 accumulation and the same BF16 output buffer. Stable expert packing is shared. Each schedule contains "
             "(expert, packed start, packed stop) descriptors. Concatenating B’s schedules exactly reproduces A’s schedule. "
             "Every synthetic token selects eight distinct experts. [Full count histograms, expert counts and trace provenance](workloads.json).", "",
             f"The requested mix copied **zero activation, weight or output bytes for bucketing**. Its schedule sizes "
             f"were {meta['descriptor_bytes']['A']}/{meta['descriptor_bytes']['B']}/{meta['descriptor_bytes']['C']} bytes "
             f"for A/B/C. Rebuilding and uploading those descriptors separately took "
             f"{meta['metadata_wall_us']['A']['median']:.1f}/{meta['metadata_wall_us']['B']['median']:.1f}/"
             f"{meta['metadata_wall_us']['C']['median']:.1f} µs wall. The main comparison supplies prepared descriptors "
             "to all arms. The profiler counted every expected grouped launch on a single stream and observed zero device "
             "copies or memsets inside the calls.", "",
             f"A and C both tested the same 12 configurations on training seeds 101 and 202. A was tuned on each whole "
             f"workload. C was timed in full bucket sweeps at the actual expert counts. The {audit['shape_count']} distinct "
             f"(M,E) choices and nine A choices were frozen before evaluation. Seeds 0/11/22 use identical routes across "
             "trials, fresh activations, 25 warmups and 120 randomized paired A/B/C rounds per workload and seed. "
             "An independent FP32 reference checks original token/slot order. All A/B outputs matched bit for bit. "
             f"[Frozen choices]({link(files['frozen'], folder)}) · [Training]({link(files['training'], folder)}) · "
             f"[Raw evaluation and profiler evidence]({link(files['evaluation'], folder)}).", ""]
    gpu = conditions["whole_run"]
    power, sm, temp = gpu["power.draw [W]"], gpu["clocks.current.sm [MHz]"], gpu["temperature.gpu"]
    text += [f"Local RTX 4060 Laptop under WSL, PyTorch {evaluation['torch']}, Triton {evaluation['environment']['triton']}. "
             f"Across {conditions['samples']} evaluation telemetry samples, SM clocks ranged {sm['min']:.0f}–{sm['max']:.0f} MHz "
             f"(median {sm['median']:.0f}), power {power['min']:.1f}–{power['max']:.1f} W (median {power['median']:.1f}), "
             f"temperature {temp['min']:.1f}–{temp['max']:.1f} °C. These whole-run readings also cover setup and checks. "
             f"[Clock and power samples]({link(files['evaluation'].with_suffix('.telemetry.csv'), folder)}) · "
             f"[Reproduction commands]({link(Path(__file__).with_name('README.md'), folder)}).", "", "## Decision", ""]
    mixed = [r for r in cases if r["mixed"]]
    wins = [r for r in mixed if r["practical_win"]]
    if wins:
        text.append("Per-bucket configuration selection paid for splitting the following workloads.")
        text.append("")
        for r in wins:
            delta = r["wall"]["A-C_us"]
            text.append(f"- **{r['label']}** saved **{delta['median']:.1f} µs per batch** "
                        f"({span(delta, 1)} µs across trials). Its smallest measured wall saving, "
                        f"{delta['min']:.1f} µs, is the conservative budget for a future bucket builder.")
        losers = [r["label"] for r in mixed if not r["practical_win"]]
        if losers:
            text += ["", "The remaining mixed workloads did not clear the 1.05× threshold on both clocks in all three trials: "
                     + ", ".join(losers) + "."]
    else:
        if all(r[clock]["A/C"]["max"] < 1 for r in mixed for clock in CLOCKS):
            text.append(f"**One tuned grouped launch beat C on all {len(mixed)} mixed workloads, in all "
                        f"{3 * len(mixed)} workload/trial comparisons, on both clocks.** "
                        "Even with bucket construction free, none left a positive time budget for a runtime bucket builder.")
        else:
            text.append("**No tested mixed workload cleared 1.05× on both clocks in all three trials.** "
                        "The full-batch measurements establish no repeatable 5% margin to spend on a runtime bucket builder.")
        wide = next(r for r in mixed if r["name"] == "wider")
        if wide["wall"]["B-C_us"]["median"] > 0 and wide["wall"]["A-C_us"]["max"] < 0:
            text += ["", f"On the wider 32-token batch, choosing tiles for its six buckets recovered "
                     f"{wide['wall']['B-C_us']['median']:.1f} µs per batch relative to B. "
                     f"C still took {abs(wide['wall']['A-C_us']['median']):.1f} µs longer than A "
                     "by the median within-trial wall difference."]
    clock_only = [r for r in mixed if r["wall_qualifies"] != r["event_qualifies"]]
    for r in clock_only:
        clock = "wall" if r["wall_qualifies"] else "event"
        text.append(f"{r['label']} crossed the threshold in every trial on the {clock} clock only.")
    return "\n".join(text) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "frozen", "evaluation", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    frozen, evaluation, audit = audit_runs(args.training, args.frozen, args.evaluation)
    audit["shape_count"] = len(frozen["buckets"])
    telemetry = telemetry_stats(args.evaluation.with_suffix(".telemetry.csv"))
    cases, trials = summarize(evaluation)
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    csv_file(folder / "trials.csv", trials)
    csv_file(folder / "configurations.csv", config_export(evaluation["workloads"], frozen))
    files = {key: getattr(args, key) for key in ("training", "evaluation", "frozen")}
    result = {"criterion": "A/C >= 1.05 on both clocks on all three held-out trials",
              "inputs_sha256": {key: sha(path) for key, path in files.items()},
              "audit": audit, "evaluation_telemetry": telemetry, "workloads": cases}
    for filename, value in (("summary.json", result), ("workloads.json", evaluation["workloads"])):
        (folder / filename).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    (folder / "report.md").write_text(make_report(cases, evaluation, audit, telemetry, files, folder), encoding="utf-8")
    print("Verified workload/seed pairs:", len(evaluation["rows"]))
    print("Qualifying mixed workloads:", [w["name"] for w in cases if w["mixed"] and w["practical_win"]])


if __name__ == "__main__":
    main()
