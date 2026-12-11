"""Pure-data evaluation of the registered rule; no GPU or kernel imports."""

import math
from statistics import median

BASELINES = ("historical", "historical_tuned", "scheduled_dot", "library_bmm")
SPECIALIZED = ("fixed_dot", "independent_simt", "shared_simt")
SEEDS = {0, 11, 22}
MODES = (("graph", "event"), ("eager", "event"), ("eager", "wall"))


def expected_grid():
    return {(m, e) for m in (1, 2, 4, 8, 16, 32, 64) for e in (1, 8, 32, 64)} | {
        (m, 64 // m) for m in (1, 2, 4, 8, 16)}


def latency(row, family, mode, clock):
    return row[mode]["strategies"][family][clock]["median_ms"]


def aggregate(values):
    return {"median": median(values), "min": min(values), "max": max(values), "trials": values}


def compare(rows, mode, clock, baseline=None, specialized=None):
    group, spec, ratios, names = [], [], [], []
    for row in rows:
        candidate = specialized or row["best_specialized_family"]
        name = baseline or min(BASELINES, key=lambda key: latency(row, key, mode, clock))
        g, s = latency(row, name, mode, clock), latency(row, candidate, mode, clock)
        names.append(name)
        group.append(g * 1000)
        spec.append(s * 1000)
        ratios.append(g / s)
    return {"baseline_names": names, "baseline_us": aggregate(group), "specialized_us": aggregate(spec),
            "speedup": aggregate(ratios)}


def evaluate(rows):
    if len(rows) != 3 or {r["seed"] for r in rows} != SEEDS:
        raise ValueError("Exactly three independent confirmation seeds required")
    rows = sorted(rows, key=lambda r: r["seed"])
    if len({r["best_specialized_family"] for r in rows}) != 1:
        raise ValueError("Specialized family must be frozen before confirmation")
    stats = {f"{mode}_{clock}": compare(rows, mode, clock) for mode, clock in MODES}
    graph_win = stats["graph_event"]["speedup"]["min"] >= 1.05
    eager_win = all(stats[key]["speedup"]["min"] >= 1.05 for key in ("eager_event", "eager_wall"))
    return {"tokens_per_expert": rows[0]["tokens_per_expert"], "active_experts": rows[0]["active_experts"],
            "specialized_family": rows[0]["best_specialized_family"],
            "distinct_weight_mib": rows[0]["distinct_down_weight_bytes"] / 2**20,
            "graph_win": graph_win, "eager_win": eager_win, "dispatch_eligible": graph_win or eager_win,
            **stats}


def validate(confirmation, tuning):
    if confirmation["status"] != "complete" or tuning["status"] != "complete":
        raise ValueError("A complete tuning and confirmation run are required")
    tuned = {(r["tokens_per_expert"], r["active_experts"]): r for r in tuning["rows"]}
    if len(tuning["rows"]) != 30 or set(tuned) != expected_grid():
        raise ValueError("Incomplete tuning grid")
    by_case = {key: [] for key in tuned}
    for row in confirmation["rows"]:
        key = (row["tokens_per_expert"], row["active_experts"])
        by_case[key].append(row)
        frozen = tuned[key]
        if row["best_specialized_family"] != frozen["best_specialized_family"]:
            raise ValueError("Post-confirmation candidate selection detected")
        for name, entry in row["attempts"].items():
            if entry["config"] != frozen["selected"][name]["config"] or not entry["correctness"]["passed"]:
                raise ValueError("Changed configuration or failed correctness")
        for mode, repetitions in (("graph", 60), ("eager", 100)):
            measurement = row[mode]
            names = set(row["attempts"])
            if len(measurement["round_orders"]) != repetitions:
                raise ValueError("Incomplete randomized rounds")
            if any(len(order) != len(names) or set(order) != names for order in measurement["round_orders"]):
                raise ValueError("Unpaired trial")
            for clocks in measurement["strategies"].values():
                for stats in clocks.values():
                    samples = stats["samples_ms"]
                    if len(samples) != repetitions or any(not math.isfinite(x) or x <= 0 for x in samples):
                        raise ValueError("Invalid timing samples")
                    if not math.isclose(median(samples), stats["median_ms"], rel_tol=1e-12):
                        raise ValueError("Stored median disagrees with raw samples")
    # Harness/kernel code, rather than subsequently added analysis files, is frozen.
    for filename in ("kernels.py", "problem.py", "measure.py", "run_experiment.py", "context.py"):
        path = "occupancy_specialized_down/" + filename
        if confirmation["source_sha256_lf"][path] != tuning["source_sha256_lf"][path]:
            raise ValueError(f"Measured source changed after tuning: {path}")
    for rows in by_case.values():
        evaluate(rows)
    return by_case
