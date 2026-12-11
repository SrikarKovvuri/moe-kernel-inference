# Investigation completion audit

This maps the supplied [request](../audit/request.md) to delivered evidence.
“Complete” refers to the investigation under the user-authorized local-GPU scope,
not to a successful optimization or a complete original A100 research evaluation.
Unavailable profiler data remain unavailable; no replacement optimization was built.

| Requested work | Delivered evidence | Status / explicit boundary |
|---|---|---|
| A: repository/source/test/benchmark audit | [implementation audit](../audit/implementation.md), [initial file/function/hash inventory](../environment/local.json) | Complete; historical and root implementations distinguished |
| A: grouped/selective/uniform flows | Audit grids, program mapping, tiles, warps, stages, rounding, layouts, buffers, reductions, synchronization; report sections 3/9 | Complete; compiler layouts/resources supplement source reasoning |
| A: true bypass and heavy-output consumption | [independent correctness](../raw_results/correctness-full.json), NaN-poison tests; K:123/171 | Verified on tested cases; no duplicate down computation found |
| A: proposal compliance | [report section 3](investigation.md#3-implementation-audit) with exact five requested status categories and source references | Complete; A100, actual decode, full pretrained layer and counters explicitly incomplete |
| B: independent numerical oracle | `common.independent_reference`, `correctness.py`, [FP64 diagnosis](../raw_results/numerical-stress-diagnostic.json) | Complete investigation; 53 cases pass, scale-4 case fails unchanged elementwise tolerance |
| B: edge cases, imbalance, active experts and traces | 54 full-shape cases; thresholds 0/1/2/4; active 8/16/32/64; six preserved real traces; original tail/dtype tests | Covered; no pretrained quality or all-input guarantee |
| B: error/nonfinite/repeat metrics | [compact metrics](measurement-summary.json), raw 374 comparisons and 324 original-strategy repeat checks | No nonfinite outputs or repeat differences; diagnostic split variant not repeat-tested |
| C: original benchmark reproduction | [60-case unchanged-protocol rerun](../raw_results/reproduction-original.json), telemetry, old artifact retained | Complete; absolute historical latencies not reproduced; power/fixed-order caveats reported |
| C: timing rigor | `common.paired_measure`; raw rounds, two clocks, means/std/percentiles, warmups, seeds, source hashes | Complete for specified protocol; three trials are not confidence intervals or exclusive hardware sessions |
| C: cold start/environment/conditions | [fresh-cache result](../raw_results/cold-start.json), [environment](../environment/local.json), continuous telemetry | Complete defined scope; context/weights initialized before first-call timing, common compilations reused |
| D: synthetic occupancy sweep | [186 rows](../raw_results/controlled-full.json): T=1–1024, four distributions, fixed-assignment controls and trace replays | Complete; controls explicitly confound singleton fraction with active experts/weight footprint |
| D: real routing applicability | [preserved manifests/traces](../inputs/manifest.json), report section 7 | Six layer-0 prefill captures; later layers and real decode unavailable |
| E: stage breakdown | [24 stage rows](../raw_results/controlled-stages.json), synthetic router in [calibration](../raw_results/calibration.json) | All requested stages measured directly, jointly, or explicitly identified as inseparable; no invented gate/up/SiLU split |
| E: allocations/copies/launches/synchronization | CPU+CUDA traces with memory instrumentation, allocation peaks, copies and API counts; eager/graph controls | Complete available evidence; isolated medians are nonadditive |
| F: singleton/mixed/heavy timelines | [nine captures](../profiling/local-v2/profile.json), [annotated figure](../plots/cuda-timeline.png) | PyTorch/CUPTI fallback used; Nsight Systems not installed |
| G: memory/compute/scheduling profiling | [PTX](../profiling/local-v2), [TTGIR/driver resource limits](../profiling/resource-limits), [metric definitions](../profiling/README.md) | Static instruction/resource facts and calculated occupancy collected; actual DRAM/cache/warp-stall counters unavailable without Nsight Compute |
| H: all seven hypotheses | [report section 12](investigation.md#12-root-cause-analysis) | Each assessed with evidence/limits; no forced conclusion where counters cannot identify the mechanism |
| I.1: GEMM vs GEMV | [24 isolated ablation rows](../raw_results/controlled-ablations.json) | Identical hidden/weights/routes/precision and preallocated outputs |
| I.2: fusion itself | Same GEMV split versus direct fused epilogue | Small benefit quantified separately from algorithm penalty |
| I.3: metadata | Dynamic/prepared/full/kernel-only stage controls | Shared preparation separated from inline selective classification |
| I.4: accumulation | Weighted combine alone and same-GEMV separate/fused control; ownership/atomics audit | No output atomics to ablate; reduction-cycle contribution not fabricated |
| I.5: fragmentation | Fixed-A singleton controls, grids, 19/19/18 launch counts and graph controls | Tested observable implications; active-SM imbalance and tails not directly measured |
| I.6: sensitivity | [nine parameter-sweep rows](../raw_results/controlled-sensitivity.json) | N/K/warps/stages varied one at a time; no default replacement or optimization search |
| Extra causal control | [24 fixed-input graph rows](../raw_results/controlled-graphs.json) | Host-submission reduction preserves main algorithm penalties; cache differences acknowledged |
| J: traffic/FLOPs/intensity/cost/Amdahl | `analytical.py`, [derived.json](derived.json), report section 11 | Logical estimates and empirical compute/copy envelopes; theoretical vendor peaks and DRAM roofline not asserted |
| K: evidence-backed ranked causes | Report section 12, linked source/PTX/timings/ablations, quantified contrasts and confidence | Complete defensible scoped explanation; exact per-stall attribution remains unresolved |
| K: eight central questions | Report section 12 answers implementation, timing reliability, isolated benefit, GEMV, scope, fixability, winning workloads and investment | Complete; no repeatable material whole-block win established |
| L: future research | Report section 14 | Prioritized, falsifiable questions about baseline, small-M, broader fusion, trace coverage, persistence and adaptation; no new strategy implemented |
| Reproducibility and preservation | [runbook](../README.md), [log](../experiment-log.md), [evidence verifier](evidence-verification.json), Git commits/pushes | Original 13-file snapshot and root code preserved; eight input files hash-checked; failures retained |
| Required report | [15-section Markdown report](investigation.md) | Complete with numerical limits and missing measurements distinguished from findings |

## Figure coverage

All figures have PNG and PDF versions, were visually inspected, and can be
regenerated with `summarize.py`. They contain units, experiment scope and baseline
labels. No figure substitutes a logical estimate for a measured counter.

| Requested visualization | Artifact |
|---|---|
| Expert occupancy | [expert-occupancy](../plots/expert-occupancy.png) |
| Full expert-block latency on both clocks | [full-block-latency](../plots/full-block-latency.png) |
| Speedup versus grouped | [speedup](../plots/speedup.png) |
| Stage breakdown, including unchanged upstream stages | [stage-breakdown](../plots/stage-breakdown.png) |
| Singleton prevalence versus speedup | [singleton-prevalence](../plots/singleton-prevalence.png) |
| Matrix algorithm and incremental fusion benefit | [gemv-and-fusion-ablation](../plots/gemv-and-fusion-ablation.png) |
| Metadata and limited sensitivity | [metadata-and-sensitivity](../plots/metadata-and-sensitivity.png) |
| Traffic and effective logical rate | [logical-traffic-and-bandwidth](../plots/logical-traffic-and-bandwidth.png) |
| Roofline-style empirical envelope | [empirical-roofline](../plots/empirical-roofline.png) |
| Annotated execution timeline | [cuda-timeline](../plots/cuda-timeline.png) |
| Stream activity, explicitly not SM occupancy | [timeline-activity](../plots/timeline-activity.png) |
| Host-launch/cache diagnostic | [graph-controls](../plots/graph-controls.png) |
| Device activity, clocks, power and temperature | [gpu-telemetry](../plots/gpu-telemetry.png) |

The plots cannot satisfy a request for **measured DRAM bandwidth or achieved SM
occupancy** because those counters were unavailable. Their titles/captions state
the substitute metric. Complete transformer-layer or end-to-end generation plots
are also not claimed: supplied-routing expert-block and synthetic router-inclusive
measurements are explicitly distinguished.

## Preservation and validation

The historical 13-file SHA-256 snapshot verifier passes. Root `src`, `tests`,
`scripts`, `configs`, `requirements` and `pyproject.toml` are unchanged from the
starting revision. Only separate investigation artifacts and CPU CI coverage were
added. No archive branch or new optimized production path was created.

Validation comprises 72 root tests, 125 preserved historical tests and 41
investigation infrastructure tests, plus lint and the artifact/source-history
verifier. The intentional scale-4 numerical failure is separate evidence and
remains a failure. The verifier checks source recoverability, timing sample counts,
summary arithmetic, assignment conservation, route hashes and expected statuses.

The scientific follow-ups in report section 14 remain work for the team. Completion
of this investigation does not imply completion of the original research proposal.
