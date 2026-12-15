"""Matched-tile diagnostic: does sharing weights across 2/4 rows help SIMT?"""

import context

# isort: split

import argparse
import random
from pathlib import Path

import torch
from common import TelemetryLog, paired_measure

from kernels import prepare_function
from measure import graph_measure, kernel_resources
from problem import check, homogeneous, reference, weights_for


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    context.configure()
    record = context.ExperimentRecord(args.output, "matched_simt_row_reuse", {"output": str(args.output)})
    record.data.update(scope="Diagnostic only; does not select kernels or change specialization eligibility",
                       fixed_tile={"bn": 32, "bk": 64, "warps": 4, "stages": 3},
                       rationale="Compare only RM=1/2/4 at one identical predeclared tile, already in the bounded catalog",
                       weight_seed=1, seeds=[0, 11, 22])
    weights = weights_for()
    with TelemetryLog(args.output.with_suffix(".telemetry.csv")):
        try:
            for seed in (0, 11, 22):
                cases = [(m, e) for m in (2, 4) for e in (1, 8, 32, 64)]
                random.Random(seed).shuffle(cases)
                for m, e in cases:
                    problem = homogeneous(m, e, seed=seed, weights=weights)
                    expected = reference(problem)
                    functions, details = {}, {}
                    for rm in (1, 2, 4) if m == 4 else (1, 2):
                        cfg = {**record.data["fixed_tile"], "rm": rm}
                        name = f"rows_{rm}"
                        fn = prepare_function(problem, "shared_simt" if rm > 1 else "independent_simt", cfg)
                        metrics = check(problem, fn, expected, repeats=3)
                        if not metrics["passed"]:
                            raise RuntimeError(f"Failed {name}: {metrics}")
                        functions[name] = fn
                        details[name] = {"config": cfg, "correctness": metrics, "resources": kernel_resources(fn)}
                    row = {**problem.description(), "seed": seed, "variants": details,
                           "eager": paired_measure(functions, warmup=20, repetitions=100, seed=seed + m + e),
                           "graph": graph_measure(functions, calls=16 if e <= 8 else 4,
                                                  warmup=10, repetitions=60, seed=seed + m + e)}
                    record.data["rows"].append(row)
                    record.save()
                    print(f"matched SIMT seed={seed} M={m} E={e}: complete", flush=True)
            record.finish()
        except Exception as exc:
            record.data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            record.save()
            raise


if __name__ == "__main__":
    main()
