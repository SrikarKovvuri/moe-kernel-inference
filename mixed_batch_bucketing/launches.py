"""Prepare pointers and row schedules once, then dispatch only grouped dot launches."""

from functools import partial

import mixed_setup  # noqa: F401

# isort: split

import torch
from common import errors
from kernels import dot_catalog, prepare_function

from batches import buckets

CONFIGS = dot_catalog()


def shape_key(m, e):
    return f"{m}x{e}"


def execute(launches):
    for launch in launches:
        launch()


class LaunchBook:
    def __init__(self, problem):
        self.problem = problem
        self.groups = buckets(problem.counts_cpu)
        self.all_experts = tuple(e for experts in self.groups.values() for e in experts)
        self.schedules = {}
        self.launches = {}
        self.plans = {}

    def schedule(self, experts, bm):
        key = (experts, bm)
        if key not in self.schedules:
            self.schedules[key] = self.problem.schedule(bm, experts)
        return self.schedules[key]

    def launch(self, experts, config_id):
        key = (experts, config_id)
        if key not in self.launches:
            cfg = CONFIGS[config_id]
            self.launches[key] = prepare_function(self.problem, "scheduled_dot", cfg,
                                                  schedule=self.schedule(experts, cfg["bm"]))
        return self.launches[key]

    def plan(self, selections):
        key = tuple(selections)
        if key not in self.plans:
            self.plans[key] = partial(execute, tuple(self.launch(experts, cfg) for experts, cfg in key))
        return self.plans[key]

    def selections(self, a_config, bucket_configs):
        single = ((self.all_experts, a_config),)
        split = tuple((experts, a_config) for experts in self.groups.values())
        tuned = tuple((experts, bucket_configs[shape_key(m, len(experts))])
                      for m, experts in self.groups.items())
        return {"A": single, "B": split, "C": tuned}

    def verify_layout(self):
        resources = {}
        for bm in sorted({c["bm"] for c in CONFIGS}):
            all_tiles = self.schedule(self.all_experts, bm)
            bucket_tiles = [self.schedule(experts, bm) for experts in self.groups.values()]
            if not torch.equal(all_tiles, torch.cat(bucket_tiles)):
                raise RuntimeError("A and B traverse different expert/row tiles")
            resources[str(bm)] = {"tiles": len(all_tiles), "descriptor_bytes": all_tiles.numel() * 4}
        return resources


def correct(batch, fn, expected, repeats=1):
    batch.problem.storage.fill_(float("nan"))
    fn()
    actual = batch.assignment_output()
    result = errors(actual, expected, atol=.005, rtol=.005)
    result["relative_l2_limit"] = .005
    result["guard_rows_unchanged"] = bool(batch.problem.storage[[0, -1]].isnan().all())
    result["bitwise_repeats"] = repeats
    result["repeat_equal"] = True
    for _ in range(repeats - 1):
        fn()
        result["repeat_equal"] &= torch.equal(actual, batch.assignment_output())
    result["passed"] = (result["passed"] and result.get("relative_l2", 1) <= .005
                        and result["guard_rows_unchanged"] and result["repeat_equal"])
    if not result["passed"]:
        raise RuntimeError(f"Incorrect original-order output: {result}")
    return result
