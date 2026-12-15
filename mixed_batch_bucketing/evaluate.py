"""Time complete mixed batches with frozen tile choices and inspect the actual launches."""

import argparse
import hashlib
import random
import tempfile
from functools import partial
from pathlib import Path

import mixed_setup as setup

# isort: split

import torch
from common import TelemetryLog, paired_measure, telemetry
from problem import weights_for

from batches import oracle, pack_batch, workloads
from launches import CONFIGS, LaunchBook, correct


def frozen_inputs(path, training, cases):
    data = setup.read_json(path)
    if data["training_sha256"] != setup.digest(training):
        raise ValueError("The frozen table belongs to a different training file")
    if data["configs"] != CONFIGS or data["measured_sources"] != setup.source_hashes():
        raise ValueError("The measured source or candidate catalog changed since tuning")
    if data["route_hashes"] != {w.name: w.describe()["route_sha256"] for w in cases}:
        raise ValueError("Route identities changed since tuning")
    return data


def selection(book, name, frozen):
    a = frozen["whole_batch"][name]["config_id"]
    by_shape = {shape: entry["config_id"] for shape, entry in frozen["buckets"].items()}
    return book.selections(a, by_shape)


def rebuild_descriptors(problem, selected):
    """Actual precomputation including allocations and CPU-to-GPU descriptor transfers."""
    return tuple(problem.schedule(CONFIGS[cfg]["bm"], experts) for experts, cfg in selected)


def control_ratios(timing):
    times = timing["strategies"]
    return {clock: times["A"][clock]["median_ms"] / times["B"][clock]["median_ms"]
            for clock in ("event", "wall")}


def material(ratios):
    return any(max(r, 1 / r) > 1.05 for r in ratios.values())


def measure_case(workload, weights, seed, order_seed, frozen):
    batch = pack_batch(workload, weights, seed)
    expected = oracle(batch)
    book = LaunchBook(batch.problem)
    layout = book.verify_layout()
    selected = selection(book, workload.name, frozen)
    methods = {label: book.plan(items) for label, items in selected.items()}
    descriptor_bytes = {}
    for label, items in selected.items():
        descriptor_bytes[label] = sum(book.schedule(ids, CONFIGS[cfg]["bm"]).numel() * 4 for ids, cfg in items)
    checks, outputs = {}, {}
    for label, fn in methods.items():
        checks[label] = correct(batch, fn, expected, repeats=3)
        outputs[label] = batch.assignment_output()
    if not torch.equal(outputs["A"], outputs["B"]):
        raise RuntimeError("Splitting exactly the same row tiles changed A/B output bits")
    if len(book.groups) == 1 and not methods["A"] is methods["B"] is methods["C"]:
        raise RuntimeError("Homogeneous control must share the single launch and frozen configuration")
    before = telemetry()
    timing = paired_measure(methods, warmup=25, repetitions=120, seed=order_seed)
    row = {"workload": workload.name, "seed": seed, "order_seed": order_seed, "gpu_before": before,
           "gpu_after": telemetry(), "stream_handle": torch.cuda.current_stream().cuda_stream,
           "route_sha256": frozen["route_hashes"][workload.name],
           "original_hidden_sha256": hashlib.sha256(batch.original_hidden.cpu().view(torch.uint8).numpy().tobytes()).hexdigest(),
           "checks_original_token_slot_order": checks, "A_B_bitwise_equal": True,
           "A_C_bitwise_equal": torch.equal(outputs["A"], outputs["C"]),
           "A_B_same_callable": methods["A"] is methods["B"], "B_C_same_callable": methods["B"] is methods["C"],
           "bc_configs_identical_buckets": sum(b[1] == c[1] for b, c in zip(selected["B"], selected["C"])),
           "layouts_by_bm": layout, "descriptor_bytes": descriptor_bytes, "bucket_only_tensor_repacking_bytes": 0,
           "shared_device_ptrs": {"hidden": batch.problem.hidden.data_ptr(), "weights": weights.data_ptr(),
                                  "output": batch.problem.out.data_ptr()},
           "launches": {label: [{"experts_in_order": list(ids), "config_id": cfg}
                                for ids, cfg in items] for label, items in selected.items()},
           "timing": timing}
    if len(book.groups) == 1:
        ratios = control_ratios(timing)
        row["control_A_over_B"] = ratios
        if material(ratios):
            same = {label: methods["A"] for label in methods}
            diag = paired_measure(same, warmup=50, repetitions=240, seed=order_seed + 90000)
            row["identical_call_diagnostic"] = diag
            row["diagnostic_A_over_B"] = control_ratios(diag)
    preps = {label: partial(rebuild_descriptors, book.problem, items) for label, items in selected.items()}
    row["separate_descriptor_construction"] = paired_measure(preps, warmup=3, repetitions=18, seed=order_seed + 1)
    return row


def profile_launches(case, weights, frozen, folder):
    """One separate CUPTI pass per strategy; no profiler surrounds latency samples."""
    batch = pack_batch(case, weights, setup.EVAL_SEEDS[-1])
    book = LaunchBook(batch.problem)
    results = {}
    for label, items in selection(book, case.name, frozen).items():
        fn = book.plan(items)
        fn()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.current_stream().synchronize()
        path = folder / "trace.json"
        prof.export_chrome_trace(str(path))
        events = setup.read_json(path)["traceEvents"]
        kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
        copies = [e["name"] for e in events if e.get("cat") in ("gpu_memcpy", "gpu_memset")]
        observed = [{"name": e["name"], "stream": e["args"]["stream"], "grid": e["args"].get("grid"),
                     "block": e["args"].get("block"), "timestamp_us": e["ts"], "duration_us": e["dur"]}
                    for e in kernels]
        if len(observed) != len(items) or copies or any("_scheduled_dot" not in e["name"] for e in observed):
            raise RuntimeError(f"Unaccounted CUDA work for {case.name} {label}: {observed}, {copies}")
        if len({e["stream"] for e in observed}) != 1:
            raise RuntimeError("More than one compute stream observed")
        results[label] = {"kernels": observed, "launch_count": len(observed), "device_copies_or_memsets": copies}
    return results


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    stream = setup.setup()
    cases = workloads()
    frozen = frozen_inputs(args.frozen, args.training, cases)
    run = setup.record(args.output, "mixed_batch_confirmation", args)
    run.data.update(frozen_sha256=setup.digest(args.frozen), training_sha256=setup.digest(args.training),
                    workloads=[w.describe() for w in cases], weight_seed=1, seeds=list(setup.EVAL_SEEDS),
                    paired_rounds=120, warmup=25, practical_speedup=1.05, timeline={})
    weights = weights_for()
    run.data["weights_sha256"] = hashlib.sha256(weights.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
    control = next(i for i, w in enumerate(cases) if w.name == "homogeneous")
    order = [(seed, control) for seed in setup.EVAL_SEEDS]
    for seed in setup.EVAL_SEEDS:
        indices = [i for i in range(len(cases)) if i != control]
        random.Random(seed).shuffle(indices)
        order.extend((seed, i) for i in indices)
    with TelemetryLog(args.output.with_suffix(".telemetry.csv")):
        try:
            for seed, index in order:
                row = measure_case(cases[index], weights, seed, 1000 * (seed + 1) + index, frozen)
                run.data["rows"].append(row)
                run.save()
                print(f"evaluated seed={seed} {cases[index].name}", flush=True)
                if row.get("diagnostic_A_over_B") and material(row["diagnostic_A_over_B"]):
                    raise RuntimeError("Persistent homogeneous A/B discrepancy. Inspect the stored control before mixed workloads.")
                if torch.cuda.current_stream() != stream:
                    raise RuntimeError("Active stream changed")
            with tempfile.TemporaryDirectory() as tmp:
                for case in cases:
                    run.data["timeline"][case.name] = profile_launches(case, weights, frozen, Path(tmp))
                observed_streams = {e["stream"] for arms in run.data["timeline"].values()
                                    for arm in arms.values() for e in arm["kernels"]}
                if len(observed_streams) != 1:
                    raise RuntimeError(f"Unexpected compute streams across profiler samples: {observed_streams}")
            run.finish()
        except Exception as exc:
            run.data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            run.save()
            raise


if __name__ == "__main__":
    main()
