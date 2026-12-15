"""Verify the measured mixed-batch comparisons using only the Python standard library."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("A", "B", "C")
CLOCKS = ("wall", "event")
SEEDS = (0, 11, 22)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_routes(workloads):
    for item in workloads:
        counts = item["counts_by_expert"]
        hist = {int(k): n for k, n in item["histogram_count_to_experts"].items()}
        require(len(counts) == 64 and Counter(counts) == hist, "Mismatched workload histogram")
        require(sum(counts) == item["tokens"] * 8 == item["assignments"], "Assignment conservation failed")
        require(sum(n > 0 for n in counts) == item["active_experts"], "Wrong active expert count")
        if item["provenance"]["kind"] == "first-layer prefill":
            path = ROOT / item["provenance"]["path"]
            capture = read(path)
            ids = capture["expert_ids"]
            actual = Counter(e for token in ids for e in token)
            require(sha(path) == item["provenance"]["file_sha256"], "Captured trace changed")
            require(all(len(set(token)) == len(token) == 8 for token in ids), "Invalid captured top-8")
            require([actual[i] for i in range(64)] == counts, "Trace counts differ from replay")
            require(capture["provenance"]["phase"] == "prefill" and capture["provenance"]["layer"] == 0,
                    "Incorrect trace phase or layer")


def audit_training(training, frozen):
    catalog = training["configs"]
    k = len(catalog)
    require(k == 12 and catalog == frozen["configs"], "A/C catalogs differ")
    previous_catalog = read(ROOT / "occupancy_specialized_down/tuning-catalog.json")
    require(catalog == previous_catalog["1"]["scheduled_dot"], "Unexpected grouped candidate space")
    whole, buckets = defaultdict(list), defaultdict(list)
    checked = 0
    for row in training["rows"]:
        samples = row["bucket_samples_us_by_shape_config"]
        rounds = row["rounds"]
        require(len(row["round_orders"]) == rounds == 24, "Missing training rounds")
        for order in row["round_orders"]:
            one = [cfgs[0] for name, cfgs in order if name == "A"]
            split = [cfgs for name, cfgs in order if name == "C"]
            require(sorted(one) == list(range(k)), "Unbalanced A training")
            if len(samples) == 1:
                require(not split, "Homogeneous training should reuse A")
            else:
                require(len(split) == k, "Unbalanced bucket sweeps")
                for index in range(len(samples)):
                    require(sorted(cfgs[index] for cfgs in split) == list(range(k)), "Unbalanced C training")
        for families in [row["A_samples_us_by_config"], *samples.values()]:
            require(len(families) == k, "Candidate omitted")
            for times in families:
                require(len(times) == rounds and all(x > 0 and math.isfinite(x) for x in times),
                        "Invalid training samples")
                checked += len(times)
        require(all(c["A"]["passed"] and c["all_buckets"]["passed"] for c in row["correctness_by_config"]),
                "Training correctness failure")
        whole[row["workload"]].append(row["A_samples_us_by_config"])
        for key, times in samples.items():
            buckets[key].append(times)
    for observations, selected in ((whole, frozen["whole_batch"]), (buckets, frozen["buckets"])):
        require(set(observations) == set(selected), "Frozen table coverage mismatch")
        for key, per_occurrence in observations.items():
            medians = [[median(times) for times in trial] for trial in per_occurrence]
            scores = [median(trial[cfg] / min(trial) for trial in medians) for cfg in range(k)]
            chosen = selected[key]
            require(chosen["config_id"] == min(range(k), key=scores.__getitem__), "Frozen winner mismatch")
            require(len(per_occurrence) == chosen["training_appearances"], "Training count mismatch")
    return checked


def clock_metrics(timing, clock):
    values = {label: 1000 * timing["strategies"][label][clock]["median_ms"] for label in ARMS}
    a, b, c = (values[key] for key in ARMS)
    return {**values, "A/B": a / b, "B/C": b / c, "A/C": a / c,
            "B-A_us": b - a, "B-C_us": b - c, "A-C_us": a - c}


def check_times(timing, rounds):
    require(len(timing["round_orders"]) == rounds, "Incomplete paired rounds")
    require(all(sorted(order) == list(ARMS) for order in timing["round_orders"]), "Incomplete A/B/C round")
    for arm in ARMS:
        for stats in timing["strategies"][arm].values():
            times = stats["samples_ms"]
            require(len(times) == rounds and all(x > 0 and math.isfinite(x) for x in times),
                    "Invalid eager sample")
            require(math.isclose(median(times), stats["median_ms"], rel_tol=1e-12), "Stored median mismatch")
    return len(ARMS) * 2 * rounds


def audit_runs(training_file, frozen_file, eval_file):
    training, frozen, evaluation = (read(path) for path in (training_file, frozen_file, eval_file))
    require(training["status"] == evaluation["status"] == "complete", "A complete training/evaluation is required")
    require(sha(training_file) == frozen["training_sha256"] == evaluation["training_sha256"], "Training hash mismatch")
    require(sha(frozen_file) == evaluation["frozen_sha256"], "Frozen table hash mismatch")
    require(frozen["measured_sources"] == training["measured_sources"] == evaluation["measured_sources"],
            "Measured source changed after freezing")
    for name, digest in frozen["measured_sources"].items():
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == digest, f"Measured source mismatch: {name}")
    cases = evaluation["workloads"]
    require(cases == training["workloads"] and len(cases) == 9, "Training/evaluation workload mismatch")
    audit_routes(cases)
    by_name = {case["name"]: case for case in cases}
    require(len(training["rows"]) == 18 and {(r["seed"], r["workload"]) for r in training["rows"]} ==
            {(s, name) for s in (101, 202) for name in by_name}, "Incomplete training matrix")
    training_samples = audit_training(training, frozen)
    require(len(evaluation["rows"]) == 27 and {(r["seed"], r["workload"]) for r in evaluation["rows"]} ==
            {(s, name) for s in SEEDS for name in by_name}, "Incomplete confirmation matrix")
    require(all(r["workload"] == "homogeneous" for r in evaluation["rows"][:3]), "Control must run first")
    streams = set()
    confirmed_samples = 0
    for row in evaluation["rows"]:
        name = row["workload"]
        counts = by_name[name]["counts_by_expert"]
        by_m = {m: [i for i, n in enumerate(counts) if n == m] for m in sorted(set(counts)) if m}
        cfg = frozen["whole_batch"][name]["config_id"]
        whole = [e for ids in by_m.values() for e in ids]
        require(row["launches"]["A"] == [{"experts_in_order": whole, "config_id": cfg}], "A launch mismatch")
        expected_b = [{"experts_in_order": ids, "config_id": cfg} for ids in by_m.values()]
        expected_c = [{"experts_in_order": ids, "config_id": frozen["buckets"][f"{m}x{len(ids)}"]["config_id"]}
                      for m, ids in by_m.items()]
        require(row["launches"]["B"] == expected_b and row["launches"]["C"] == expected_c,
                "B/C order or frozen configuration mismatch")
        require(row["A_B_bitwise_equal"] and row["route_sha256"] == by_name[name]["route_sha256"],
                "Output bits or routes differ")
        for label in ARMS:
            require(row["checks_original_token_slot_order"][label]["passed"], "Oracle failure")
            trace = evaluation["timeline"][name][label]
            require(len(trace["kernels"]) == len(row["launches"][label]) == trace["launch_count"], "CUDA count mismatch")
            require(not trace["device_copies_or_memsets"], "Unexpected CUDA copy")
            for kernel in trace["kernels"]:
                require("_scheduled_dot" in kernel["name"], "Unexpected CUDA kernel")
                streams.add(kernel["stream"])
        confirmed_samples += check_times(row["timing"], 120)
        check_times(row["separate_descriptor_construction"], 18)
        if name == "homogeneous":
            require(row["A_B_same_callable"] and row["B_C_same_callable"], "Invalid identical-launch control")
            ratios = row.get("diagnostic_A_over_B", row["control_A_over_B"])
            require(all(max(x, 1 / x) <= 1.05 for x in ratios.values()), "Unresolved control discrepancy")
    require(len(streams) == 1, "Multiple CUDA streams")
    return frozen, evaluation, {"training_shape_samples_including_shared_control": training_samples,
                                "confirmation_event_and_wall_samples": confirmed_samples,
                                "profiled_stream": next(iter(streams))}


def telemetry_stats(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [{key.strip(): value.strip() for key, value in row.items()} for row in csv.DictReader(stream)]
    summary = {}
    for key in ("temperature.gpu", "power.draw [W]", "clocks.current.sm [MHz]",
                "clocks.current.memory [MHz]", "utilization.gpu [%]"):
        values = [float(row[key].split()[0]) for row in rows if row[key] != "[N/A]"]
        summary[key] = {"min": min(values), "median": median(values), "max": max(values)}
    return {"samples": len(rows), "whole_run": summary}
