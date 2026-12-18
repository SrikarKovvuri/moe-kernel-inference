# Inference planning mockups

This folder contains nonfunctional design scaffolding for an inference planning
system. No component executes inference, launches kernels, probes devices, reads
checkpoints, captures traces, or measures performance. There are no fabricated
benchmark results or claims of working optimizations.

The `.py.example` extension keeps sketches out of ordinary Python imports and
pytest collection. Configuration examples also use `.example` extensions.
Nothing is installed or connected to existing application code, packaging, CI,
or entry points. This entire folder can be deleted independently.

## Component areas

| Area | Sketches | Scope |
| --- | --- | --- |
| routing | 4 | Expert affinity, capacity, token partitions, overflow |
| scheduling | 4 | Wavefronts, streams, dependencies, microbatches |
| memory | 4 | Workspace, lifetimes, transfers, layouts |
| kernels | 4 | Launch geometry, fusion, precision, device metadata |
| profiling | 4 | Traces, counters, latency, comparisons |
| configuration | 4 | Experiments, policies, compatibility, manifests |
| top-level interfaces | 8 | Routing, dispatch, budgets, overlap, selection, tuning, telemetry, capture |

Each area includes an interface inventory and an illustrative scenario file.
Every proposed operation returns an explicit `unimplemented` result. Enabling
an options flag does not activate an implementation.
