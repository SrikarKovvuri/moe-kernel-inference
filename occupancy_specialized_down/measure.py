"""Reuse paired eager clocks; graph controls retain raw replay samples."""

import context  # noqa: F401

# isort: split

import torch
from common import paired_measure, summary


def graph_measure(functions, *, calls, warmup=10, repetitions=60, seed=0):
    graphs = {}
    for label, fn in functions.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(calls):
                fn()
        graphs[label] = graph
    timing = paired_measure({key: graph.replay for key, graph in graphs.items()},
                            warmup=warmup, repetitions=repetitions, seed=seed)
    replay = timing["strategies"]
    timing["strategies"] = {key: {clock: summary([sample / calls for sample in stats["samples_ms"]])
                                 for clock, stats in clocks.items()} for key, clocks in replay.items()}
    timing.update(mode="cuda_graph_per_call", cuda_graphs=True, calls_per_graph=calls,
                  unscaled_replay_timings=replay)
    return timing


def kernel_resources(fn):
    compiled = fn()
    if not hasattr(compiled, "metadata"):
        return {"backend": "PyTorch library"}
    return {"registers_per_thread": compiled.n_regs, "spill_count": compiled.n_spills,
            "shared_bytes": compiled.metadata.shared, "num_warps": compiled.metadata.num_warps,
            "num_stages": compiled.metadata.num_stages,
            "kernel_name": compiled.metadata.name}

