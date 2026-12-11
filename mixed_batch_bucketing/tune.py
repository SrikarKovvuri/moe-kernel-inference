"""Benchmark every whole-batch and per-bucket tile in the actual batch context."""

import argparse
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

import mixed_setup as setup

# isort: split

import torch
from common import TelemetryLog, telemetry
from kernels import HISTORICAL_CONFIG
from problem import weights_for

from batches import oracle, pack_batch, workloads
from launches import CONFIGS, LaunchBook, correct, shape_key

ROUNDS = 24


def make_trials(case, seed, *, rounds=ROUNDS):
    """A blocked design gives each bucket one observation of each config per round."""
    rng = random.Random(seed)
    k = len(CONFIGS)
    groups = list(case.groups)
    for _ in range(rounds):
        labels = [("A", (i,)) for i in range(k)]
        if len(groups) > 1:
            assignments = [rng.sample(range(k), k) for _ in groups]
            labels.extend(("C", tuple(configs)) for configs in zip(*assignments))
        rng.shuffle(labels)
        yield labels


def tune_batch(batch, expected, seed):
    book = LaunchBook(batch.problem)
    layout = book.verify_layout()
    whole, split, checks = [], [], []
    group_ids = list(book.groups.values())
    for cfg in range(len(CONFIGS)):
        single = book.plan(((book.all_experts, cfg),))
        divided = book.plan(tuple((ids, cfg) for ids in group_ids))
        whole.append(single)
        split.append(divided)
        single_check = correct(batch, single, expected)
        split_check = single_check if single is divided else correct(batch, divided, expected)
        checks.append({"config": cfg, "A": single_check, "all_buckets": split_check})
    for _ in range(3):
        for single, divided in zip(whole, split):
            single()
            divided()
    torch.cuda.synchronize()

    # Allocate and initialize timing events first. Each pass is queued on one stream.
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(1 + len(group_ids))]
    for mark in marks:
        mark.record()
    marks[-1].synchronize()
    primer = whole[CONFIGS.index(HISTORICAL_CONFIG)]
    pieces = [[book.launch(ids, cfg) for cfg in range(len(CONFIGS))] for ids in group_ids]
    whole_times = [[] for _ in CONFIGS]
    bucket_times = {shape_key(m, len(ids)): [[] for _ in CONFIGS] for m, ids in book.groups.items()}
    keys = list(bucket_times)
    ordered = []
    for trials in make_trials(book, seed):
        order = []
        for family, configs in trials:
            primer()
            marks[0].record()
            if family == "A":
                whole[configs[0]]()
                marks[1].record()
                end = 1
            else:
                for index, cfg in enumerate(configs):
                    pieces[index][cfg]()
                    marks[index + 1].record()
                end = len(configs)
            marks[end].synchronize()
            times = [marks[j].elapsed_time(marks[j + 1]) * 1000 for j in range(end)]
            if family == "A":
                whole_times[configs[0]].append(times[0])
                if len(keys) == 1:
                    bucket_times[keys[0]][configs[0]].append(times[0])
            else:
                for key, cfg, duration in zip(keys, configs, times):
                    bucket_times[key][cfg].append(duration)
            order.append([family, list(configs)])
        ordered.append(order)
    return {"layout": layout, "correctness_by_config": checks, "warmup_full_passes_per_config": 3,
            "rounds": ROUNDS, "order_seed": seed, "round_orders": ordered,
            "A_samples_us_by_config": whole_times, "bucket_samples_us_by_shape_config": bucket_times}


def select(appearances):
    normalized = []
    for samples in appearances:
        if len(samples) != len(CONFIGS) or any(len(times) != ROUNDS for times in samples):
            raise ValueError("Incomplete training observations")
        timings = [median(times) for times in samples]
        best = min(timings)
        if best <= 0:
            raise ValueError("Training interval below timer resolution")
        normalized.append([t / best for t in timings])
    scores = [median(column) for column in zip(*normalized)]
    return {"config_id": min(range(len(scores)), key=scores.__getitem__),
            "relative_scores_catalog_order": scores, "training_appearances": len(appearances)}


def freeze(rows, previous):
    full, bucket = defaultdict(list), defaultdict(list)
    for row in rows:
        full[row["workload"]].append(row["A_samples_us_by_config"])
        for key, samples in row["bucket_samples_us_by_shape_config"].items():
            bucket[key].append(samples)
    choices = {key: select(all_samples) for key, all_samples in sorted(bucket.items())}
    for key, value in choices.items():
        value["previous_exact_shape_config_id"] = previous.get(key)
    return {"whole_batch": {name: select(samples) for name, samples in sorted(full.items())},
            "buckets": choices}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--freeze", type=Path, required=True)
    args = p.parse_args()
    if args.freeze.exists():
        p.error("Choose a fresh frozen configuration path")
    setup.setup()
    cases = workloads()
    previous_path = setup.PREVIOUS / "raw_results/tuning.json"
    previous = {shape_key(r["tokens_per_expert"], r["active_experts"]):
                CONFIGS.index(r["selected"]["scheduled_dot"]["config"])
                for r in setup.read_json(previous_path)["rows"]}
    run = setup.record(args.output, "mixed_batch_training", args)
    run.data.update(configs=CONFIGS, workloads=[case.describe() for case in cases],
                    weight_seed=1, training_seeds=setup.TRAIN_SEEDS, previous_tuning_sha256=setup.digest(previous_path))
    weights = weights_for()
    with TelemetryLog(args.output.with_suffix(".telemetry.csv")):
        try:
            for seed in setup.TRAIN_SEEDS:
                indices = list(range(len(cases)))
                random.Random(seed).shuffle(indices)
                for index in indices:
                    case = cases[index]
                    batch = pack_batch(case, weights, seed)
                    expected = oracle(batch)
                    before = telemetry()
                    result = tune_batch(batch, expected, seed * 100 + index)
                    run.data["rows"].append({"workload": case.name, "seed": seed, "gpu_before": before,
                                             **result, "gpu_after": telemetry()})
                    run.save()
                    print(f"tuned seed={seed} {case.name}", flush=True)
            frozen = freeze(run.data["rows"], previous)
            run.finish()
            setup.write_json(args.freeze, {"schema": 1, "kernel": "occupancy_specialized_down/kernels.py::_scheduled_dot",
                                          "configs": CONFIGS, "training_seeds": list(setup.TRAIN_SEEDS),
                                          "training_sha256": setup.digest(args.output), "measured_sources": setup.source_hashes(),
                                          "route_hashes": {r["name"]: r["route_sha256"] for r in run.data["workloads"]},
                                          **frozen})
        except Exception as exc:
            run.data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            run.save()
            raise


if __name__ == "__main__":
    main()
