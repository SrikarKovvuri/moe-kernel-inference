# PhaseMoE: investigation of the first selective-fusion implementation

Measured 11 December 2026. Original implementation: `386b9ce9bc902cd4dbbde7d5fe28eeaa535ae446`.
Investigation starts from `2c4c6a4184f9c5fea39a1262e16667febe6c07bb`.
The supplied [research proposal and investigation request](../audit/request.md) are authoritative.
The user approved the local RTX 4060 Laptop in place of the proposed A100.

## 1. Executive summary

**This implementation does not establish a repeatable complete-block advantage for selective fusion. The evidence supports several concrete implementation and workload limitations, rather than the blanket explanation that “memory eats the gains.”**

- Singleton experts really bypass grouped down GEMM. Their down projection and weighted accumulation really execute inside the combine kernel. This is not accidental double computation.
- The direct down path uses FP32 multiply/reduction instructions instead of Tensor Core matrix instructions. With identical hidden inputs and preallocated outputs, its GEMV takes 1.02x the grouped-down time for 64 singleton assignments, about 1.32x for one token in eager execution, and 18.15x for 512 balanced tokens. These are median ratios across three trials; graph controls preserve the disadvantage.
- Fusion itself can help the same GEMV algorithm slightly. For 512 balanced tokens, separate GEMV plus combine divided by fused GEMV/combine is 1.012x in eager execution and 1.008x with graphs. That small saving cannot compensate for the down algorithm's large loss at higher expert occupancies.
- Selective fusion leaves the full projected buffer allocated, retains a down-kernel launch even when every expert is light, and makes combine more general even when no expert is light. At 512 balanced tokens, graph down+combine takes 1.351 ms grouped versus 1.776 ms hybrid in trial 0, despite there being no singleton work to accelerate.
- Sorting/metadata and gate/up are substantial common costs. An artificial control that eliminates **all** down/combine work yields only about 1.20x full-block speedup at T=1 and 1.35x at T=8 balanced. Eliminating only singleton intermediate traffic has a smaller opportunity.
- The six available real routing captures are first-layer prefill. Only 0.14–0.81% of their assignments belong to singleton experts. This supports a workload limitation for these traces; it says nothing conclusive about real decode or later layers.

The randomized full sweep covers 62 configurations and three trials each. No configuration exceeds a 2% hybrid gain on **both** clocks in **all three** trials. This is a descriptive reproducibility check, not a significance test or proof that selective execution can never win.

Standard-scale numerical tests pass, but a scale-4 input fails the original elementwise tolerance in all seven compared variants. That failure is preserved and explained below. No A100 results, achieved occupancy counters, cache hit rates or measured DRAM traffic are claimed. Original kernels and baseline source remain unchanged; added kernels are diagnostic controls only.

## 2. Research question

Can per-expert execution choices improve a single GPU MoE block beyond choosing one strategy for the whole workload? Here the specific choice is grouped matrix multiplication for heavier experts and direct down-projection computation inside output combination for experts with at most one assigned token.

Let `M_e` be the token count for expert `e`, `T` the input-token count, and `A=8T` the number of token/expert assignments. The expert computes

```text
g = X_e W_gate,e       u = X_e W_up,e
h = SiLU(g) * u        z = h W_down,e
Y[t] = sum over its 8 selected slots of routing_weight[t,slot] * z[t,slot]
```

Dimensions are H=2048, I=1024, E=64 and top-k=8. BF16 expert weights for one layer occupy 768 MiB. The [pinned upstream configuration](https://huggingface.co/allenai/OLMoE-1B-7B-0924/resolve/6d84c48581ece794365f2b8e9cfb043c68ade9c5/config.json), copied to [environment/olmoe-config.json](../environment/olmoe-config.json), agrees with the repository dimensions and default lack of post-top-k normalization.

An expert's **occupancy** here means `M_e`; GPU **warp occupancy** means resident warps relative to a device limit. These are different quantities. This is single-GPU execution, not distributed expert parallelism. Each expert does not receive its own CUDA stream or independent kernel launch: programs in shared grids select experts from metadata.

## 3. Implementation audit

The detailed [source audit](../audit/implementation.md) records grids, ownership, tiles, strides, rounding, buffers, synchronization and benchmark behavior. Source aliases below refer to preserved files:

- **K:** [triton_backend.py](../../approach_1_individual_kernel_fusion/src/phasemoe/triton_backend.py).
- **R:** [routing.py](../../approach_1_individual_kernel_fusion/src/phasemoe/routing.py).
- **P:** [reference.py](../../approach_1_individual_kernel_fusion/src/phasemoe/reference.py).
- **B:** [benchmark.py](../../approach_1_individual_kernel_fusion/src/phasemoe/benchmark.py).

All strategies first run `pack_routes` (R:57) and `prepare` (K:203): stable argsort, inverse scatter, counts, offsets, and cumulative tile counts. Gate/up gathers original token rows through sorted assignment IDs; there is no separate packed-activation copy. `_gate_up` (K:55) fuses two grouped GEMMs, BF16 rounding, SiLU and multiplication into a BF16 hidden buffer. Routing itself is supplied by the caller.

| Strategy | Down path | Combine path | Materialized projected output | Observed CUDA kernels/call |
|---|---|---|---|---:|
| Grouped | `_down`, threshold forced to zero | Read projected rows, FP32 weighted sum, BF16 output | All A×H rows | 19 |
| Hybrid/selective | `_down` executes dot/store only when `M_e>1` | Direct GEMV for light rows; projected rows for heavy experts | Full A×H allocation; only heavy rows written | 19 |
| Uniformly fused | No `_down` launch | Direct GEMV for every selected slot | None | 18 |

Counts include 16 shared metadata kernels in the measured PyTorch environment, plus 3/3/2 compute kernels. Copies are counted separately. The counts were measured at T=1, 8 and 512, not assumed for every software version.

`_gate_up` and `_down` use M/N/K=16/64/32 with four warps. Their row grid capacity is `ceil(A/16)+63`; `_expert_tile` (K:44) scans 64 cumulative tile ends in every program. Excess programs return. `_combine` (K:146) has grid `(T, ceil(H/32))`, four warps and reduction chunks of 128. Each program owns one token's 32 output columns and loops serially over its eight selected experts. Direct down performs FP32 products and K reductions, rounds each down result to BF16, then weights/accumulates in FP32. The compiler default is three pipeline stages in this environment.

There are no output atomics and no explicit CPU route-count transfers inside `moe_triton` (K:283). `_down`'s threshold branch is at K:123; the direct-versus-projected decision is at K:171–186. The full projected allocation is at K:238. The all-fused path skips down at K:314–318. NaN-poison tests independently verify these branches.

The grouped baseline is a real grouped Triton implementation, but is not proven competitive with a production MoE backend. At T=1 there are 8 useful expert row tiles but capacity for 64; each active tile has only one valid row of 16. Masks avoid invalid loads/stores, not all nominal matrix arithmetic. These inefficiencies are shared confounders, not evidence of an optimal baseline.

Updated proposal compliance uses the requested status categories. “Verified” is restricted to the documented inputs and hardware.

| Proposal requirement | Status | Exact source and evidence; remaining gap |
|---|---|---|
| OLMoE dimensions and BF16 expert computation | Fully implemented and verified | `config.py:7`, `MoEConfig`; K:194 `require_triton`; pinned model config; full-shape runs |
| Per-expert fusion choice, initially singletons | Fully implemented and verified | K:123 `_down`, K:171 `_combine`, K:283 `moe_triton`; poisoned light rows remain unwritten |
| Direct light-expert down and weighted accumulation | Fully implemented and verified | K:172–191 `_combine`; independent correctness and PTX |
| Heavy grouped output consumed by the same combine | Fully implemented and verified | K:184–190 `_combine`; mixed workloads and poison tests |
| Broader occupancy thresholds | Partially implemented | K:288 threshold argument; original `tests/test_triton.py:20`; thresholds 0/1/2/4 checked numerically, no broad performance claim |
| Grouped, uniform and selective comparison | Fully implemented and verified | K:289 strategy argument, K:314; B:227 CLI; original reproduction and randomized comparisons |
| A100 evaluation | Missing | No A100 available; local GPU substituted with explicit user authorization |
| Single-GPU layer scope | Fully implemented and verified | K:194 device contract and K:283 entrypoint; local CUDA execution |
| Prefill and decode evaluation | Partially implemented | B:182 token-count labels; new `workload_cases` sweeps T=1–1024; actual generation/decode absent |
| Real routing traces | Partially implemented | Initial B:149 uses `synthetic_routing`; six layer-0 prefill captures replayed by `workloads.real_routes`; no later-layer/decode captures |
| Complete MoE layer latency | Partially implemented | K:283 and B:187 time supplied-routing expert block; `calibrate.py:main` adds synthetic router, not pretrained layer parity |
| Resource usage | Partially implemented | B:175 allocator measurement; nine traces, PTX and loaded-kernel resource ceilings; dynamic hardware counters unavailable |
| Metadata overhead | Fully implemented and verified | R:57 `pack_routes`, K:203 `prepare`, K:291/310 prepared metadata; stage/prepared controls and timelines |
| Numerical correctness across input regimes | Implemented but potentially incorrect | P:59/75 references, K:55/105/146 kernels; fixed tolerance fails scale-4 input, ambient-autocast reference caveat; standard-scale tests pass |
| General benefit beyond a batch-wide choice | Unable to verify | No consistent full-block advantage established; this is a research outcome, not a missing `strategy` switch |

## 4. Experimental environment

[local.json](../environment/local.json) records the inventory, exact package versions, CPU, driver diagnostics, processes and device properties. Runs also record Git state, source hashes and GPU conditions.

| Item | Observed configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop; compute capability 8.9; 24 SMs |
| Memory | 8,585,216,000 bytes reported VRAM; 32 MiB L2 |
| SM limits | 1,536 threads, 65,536 registers, 102,400 bytes shared memory per SM |
| Host | Intel Core Ultra 9 185H; WSL2 Ubuntu; Linux 5.15.153.1 |
| Software | Python 3.12.3; PyTorch 2.9.0+cu128; Triton 3.5.0; CUDA runtime 12.8 |
| Driver report | 621.14 KMD; driver-supported CUDA UMD 13.5, distinct from PyTorch runtime |
| Execution | One Python CPU thread; resident GPU tensors; BF16 expert storage; FP32 oracle with autocast disabled |
| Profilers | PyTorch CPU+CUDA/CUPTI available; Nsight Systems/Compute not installed in checked locations |

No system dependencies, paid compute or privileged clock settings were changed. Clocks were not locked and the laptop was not proven exclusive. In the 466 full-sweep telemetry samples, SM clocks ranged 1530–2625 MHz (median 2160), memory clocks 7001–8001 MHz, temperature 38.9–72.3 C, and observed power 10.39–55.34 W. Samples include correctness checks and host gaps; they are not per-kernel telemetry.

![GPU conditions during the full sweep](../plots/gpu-telemetry.png)

## 5. Numerical correctness

`common.independent_reference` uses FP32 `F.linear`, Python-built expert token/slot lists, and explicit slot-order summation. It does not call historical route packing, the historical reference, or the Triton kernels. A second oracle emulates BF16 projection/hidden/down/output boundaries. An FP64 calculation diagnoses the stress failure. No reference is timed as an optimized competitor.

The [54-case run](../raw_results/correctness-full.json) contains empty inputs; T=1 through 512; balanced, uniform, skewed and long-tail routing; mixed/singleton-heavy cases; active-expert counts 8/16/32/64; six real-route replays; and input scales 0.25 and 4. Thresholds 0/1/2/4 and the separate-GEMV diagnostic are compared on the same tensors. Original tests additionally cover small/tail dimensions and other dtypes. The full latency sweep independently checks its T=1024 cases before timing.

Acceptance requires every element to satisfy `abs(error) <= 0.02 + 0.03*abs(reference)` **and** relative L2 error <=1%. The original BF16 elementwise tolerance is retained to avoid moving the goalposts; BF16 intermediate rounding motivates a nonzero tolerance, but does not establish this tolerance for arbitrary activation scales. Relative L2 measures global error; the elementwise test still catches cancellation near zero. Maximum relative error uses a documented 1e-4 denominator floor and is not the sole pass criterion.

Across standard-scale checks, the largest absolute error is 0.00838745; the largest per-check mean absolute error is 0.00074064; maximum relative L2 is 0.00443828; minimum cosine similarity is 0.99999053. All 374 variant checks are finite. The 324 repeat checks on original strategies are bitwise identical over three calls. The 50 separate-GEMV checks do not claim a repeatability test.

**The full correctness artifact intentionally has `status=failed`.** All first 53 cases pass; the scale-4 final case fails in seven variants. At token 0, column 363:

| Computation | Value |
|---|---:|
| FP64 mathematical reference | -0.09760323 |
| FP32 mathematical reference | -0.09760427 |
| Rounded oracle / historical PyTorch / grouped output | -0.07275391 |
| Absolute error against FP32 at that element | 0.02485037 |
| Allowed error at that element | 0.02292813 |

The largest absolute error elsewhere is 0.05283356 but is within its larger relative allowance. Exactly one of 16,384 output elements violates the elementwise test. All strategies fail at the same coordinate, and rounded-oracle comparisons pass. The [FP64 diagnostic](../raw_results/numerical-stress-diagnostic.json) supports a shared intermediate-rounding limitation rather than a selective-only indexing defect. It does not prove that such error is acceptable to a pretrained model. The historical reference also inherits ambient autocast; the independent oracle disables it, and the root reference already contains its earlier fix.

Poisoning the projected buffer with NaNs confirms light rows remain NaN after selective down, heavy rows become finite, and normal-scale hybrid combination is correct. This rejects both accidental recomputation of singleton grouped down and accidental reads of unwritten singleton rows. Performance conclusions use separately checked standard-scale inputs only.

## 6. Benchmark methodology

The original benchmark is reproduced unchanged: 60 combinations of T=1/8/32/128/512, three distributions and four backends including PyTorch. It uses seeds 0/1/2 for routes/weights/inputs, 20 warmups and 100 paired CUDA-event/synchronized-wall samples. Correctness and JIT precede steady timing. Its backend order is fixed.

The controlled harness uses the same input, weights and routes for each comparison, warms every strategy 20 times, then randomizes strategy order within each of 100 rounds. Three trials change route/input/order seeds (0/11/22), while sharing weight seed 1. Event and synchronized wall measurements refer to the same call. Raw samples, round order, mean, standard deviation, median, p10/p90/p95/p99, min and max are retained. Trial ranges are not confidence intervals; samples within a trial are not independent fresh model loads. No outlier filtering is applied.

The full path includes eager metadata, allocation and dispatch. Prepared-metadata comparisons explicitly exclude packing; isolated down/combine comparisons preallocate outputs identically. Input generation, reference evaluation, host transfers, model loading and profiler instrumentation are outside ordinary timings. Events on a stream can include host submission gaps between kernels; wall time also includes synchronization/host overhead. Neither is silently relabeled as pure hardware execution.

Graph controls capture four calls with fixed hidden tensors, weights, routes and outputs, then take 40 randomized replays per strategy after 10 warmups. Reported times are divided by four; raw replay times are retained. These isolate down/combine behavior and change cache/dispatch conditions. They are not complete-serving measurements.

Fresh-cache first-call wall times at T=8 uniform are grouped 5428.89 ms, hybrid 1014.00 ms, fused 578.85 ms. CUDA context and weights were already initialized; later strategies reuse common gate/up compilation. These are not independent process cold starts or full-model load times. The much smaller “first invocation” field in ordinary timing may already follow a correctness compilation and is not a cold-start claim.

Historical absolute numbers did not reproduce. For uniform T=8, old grouped/hybrid/fused medians were 60.003/60.639/65.762 ms; the unchanged-protocol rerun measured 4.014/3.467/3.715 ms. At T=512 they changed from 96.593/100.202/314.802 to 5.199/5.451/29.668 ms. The old power diagnostic recorded P8, 210 MHz SM, 405 MHz memory and a 15 W cap; current active runs commonly reach P0 and about 55 W. This is strong evidence that the old operating conditions are unsuitable as a current absolute reference. A single old snapshot cannot prove the clocks of every old sample or support a precise clock-based correction. Fixed-order small-batch wins require randomized confirmation and were not consistently retained.

## 7. Workload characterization

`workloads.describe` records all 64 expert counts, active/empty/singleton counts, singleton fractions among experts and assignments, means/medians over all and active experts, maximum, variance and standardized third moment. Assignment fraction is essential: six singleton experts can still represent less than 1% of work.

The full sweep uses T=1,2,4,8,16,32,64,128,256,512,1024 with uniform-random, cyclic balanced, skewed and rank^-1.5 long-tail synthetic routes. Long-tail routing samples without replacement; it is a mathematical stress distribution, not a learned router claim. T=8 and 32 also hold assignment count fixed while replacing 0/8/16/32/48/56 assignments with singleton experts. At T=8 the final control has 64 singletons because the eight residual original experts also become singletons. Active-expert count and distinct weight footprint change with this control, so it does not isolate scheduling fragmentation alone. With E=64 and top-k=8, all assignments can be singleton only when T<=8.

The eight [preserved input/capture files](../inputs/manifest.json) are byte-identical to Git revision `905a50cfe5eadce872ee6e7bfc859863c4e0083b`. Six are routing traces:

| Layer-0 prefill capture | T | Active experts | Singleton experts | Singleton assignments | Maximum M_e |
|---|---:|---:|---:|---:|---:|
| first-layer probe 00 | 88 | 60 | 4 | 0.568% | 71 |
| first-layer probe 01 | 87 | 64 | 1 | 0.144% | 79 |
| first-layer probe 02 | 93 | 62 | 6 | 0.806% | 69 |
| wikitext probe 00 | 128 | 60 | 2 | 0.195% | 90 |
| wikitext probe 01 | 128 | 64 | 3 | 0.293% | 94 |
| wikitext probe 02 | 128 | 62 | 2 | 0.195% | 104 |

These replays preserve real IDs and routing probabilities but use synthetic activations and expert weights. They characterize routing applicability, not pretrained output quality. No new full-model download was required. The roughly 7B-parameter model's BF16 weights exceed local 8 GiB VRAM before activations/KV cache; offload or a larger GPU would change the scope of full-model measurement.

![Expert occupancy](../plots/expert-occupancy.png)
![Fixed-assignment singleton sweep](../plots/singleton-prevalence.png)

## 8. Complete layer performance and stage breakdown

The principal measurement is the **complete supplied-routing expert block**, not an entire transformer layer. Table entries are medians of three trial medians. Speedups are medians of within-trial grouped/variant ratios, so they need not equal a ratio of the displayed aggregate latencies.

| Uniform synthetic tokens | Grouped event ms | Hybrid event ms | Fused event ms | Hybrid event speedup, trial range | Hybrid wall speedup, median |
|---:|---:|---:|---:|---|---:|
| 1 | 1.059 | 1.094 | 1.069 | 0.968x [0.948, 1.027] | 0.970x |
| 8 | 3.102 | 3.060 | 3.209 | 1.014x [0.974, 1.026] | 1.012x |
| 128 | 4.576 | 4.691 | 9.641 | 0.979x [0.975, 0.999] | 0.981x |
| 512 | 5.639 | 6.069 | 30.232 | 0.922x [0.917, 0.952] | 0.939x |
| 1024 | 8.775 | 9.841 | 60.981 | 0.892x [0.885, 0.908] | 0.892x |

The full [CSV](full-block-summary.csv), [derived trial ranges](derived.json), and [raw samples](../raw_results/controlled-full.json) include every distribution/control/trace. Balanced and skewed cases also fail to establish a repeatable material full-block win. Real-prefill replay differences cluster near parity with small mixed-sign gains; the criterion of >2% on both clocks in every trial is met by none of the 62 configurations. A few percent in a single run is insufficient to assert a general benefit under these conditions.

![Complete expert-block event and wall latency](../plots/full-block-latency.png)
![Speedup across distributions](../plots/speedup.png)

The separate [router-inclusive control](../raw_results/calibration.json) performs a synthetic BF16 linear router, FP32 softmax/top-8, and the expert block on each call. It has no attention/norm and does not assert pretrained layer parity:

| T | Router alone, event ms | Router+grouped ms | Router+hybrid ms | Router+fused ms |
|---:|---:|---:|---:|---:|
| 1 | 0.207 | 1.446 | 1.569 | 1.530 |
| 8 | 0.278 | 3.404 | 3.445 | 3.528 |
| 128 | 0.520 | 4.932 | 4.958 | 9.662 |
| 512 | 0.773 | 5.747 | 6.298 | 30.334 |

These are a separate experiment with random router weights, not terms to add to the earlier table. Adding routing does not reveal a selective advantage in this control.

The stage harness measures individual callable regions under the same randomized protocol. Selected three-trial median event timings follow. They are **not additive**: isolated calls alter cache state, output lifetimes and host gaps.

| Isolated region (ms) | T=1 uniform | T=8 mixed, 32 replaced | T=512 balanced |
|---|---:|---:|---:|
| Pack routes + tile metadata | 0.580 | 0.833 | 1.478 |
| Gate/up/SwiGLU | 0.363 | 1.471 | 2.531 |
| Grouped down | 0.120 | 0.784 | 1.439 |
| Heavy-only down | 0.113 | 0.244 | 1.446 |
| Grouped combine | 0.098 | 0.163 | 0.431 |
| Hybrid direct-down/combine | 0.161 | 0.730 | 0.828 |
| Full grouped in this stage experiment | 1.080 | 3.013 | 5.196 |
| Full hybrid in this stage experiment | 1.096 | 2.999 | 5.809 |

At T=1 the heavy-down kernel has no dot work, yet its launch/lookup path remains. At T=512 balanced there are no light experts, heavy-down is unchanged, and hybrid combine becomes roughly twice as expensive in isolation. This is an implementation penalty even when the optimization never applies. At mixed T=8, saved down work is largely exchanged for added combine work.

| Requested stage | How measured; boundary |
|---|---|
| Router / expert selection | Synthetic linear+softmax+top-k control above; original backend receives routes |
| Sorting / assignment metadata | `metadata_pack_only`, `metadata_tile_ends_only`, combined `prepare`; raw stage results and CPU profiler ranges |
| Token dispatch/gather | Gather happens inside gate/up; no separate activation-packing launch |
| Gate, up and SwiGLU | One fused kernel; report their combined time, not invented independent timings |
| Singleton detection | Inline expert-count comparisons in down/combine; standalone mask timing is explicitly a new diagnostic, not original overhead |
| Grouped/specialized down | Grouped/heavy stage timings and split-GEMV ablation |
| Routing weights / output accumulation | Grouped combine alone; direct-down/combine together; same-GEMV separate/fused control |
| Allocations / copies | Eager path includes caching allocator calls; profiler records CPU allocation events, peaks and actual DtoD copies |
| Synchronization / launch | API timelines, event-versus-wall, empty/event and one-store references, eager-versus-graph controls |

![Isolated stage measurements and full block](../plots/stage-breakdown.png)

## 9. GPU kernel profiling

[Nine PyTorch/CUPTI traces](../profiling/local-v2/profile.json) capture three warmed calls for singleton-heavy T=1 balanced, mixed T=8, and heavy T=512 balanced, across all strategies. Nsight Systems was unavailable. The annotated timelines use the second call; profiler overhead makes their absolute durations unsuitable for ordinary speed comparisons.

![Annotated CUDA execution timelines](../plots/cuda-timeline.png)

Each grouped/hybrid call has 19 CUDA kernels; fused has 18. The three DtoD copies per call belong to sort/argsort operations. No HtoD/DtoH route-count transfer is present in these traces. The explicit final synchronize and profiler shutdown account for observed `cudaDeviceSynchronize`; source inspection finds no data-dependent synchronize in steady execution. CPU allocation events do not imply fresh `cudaMalloc`: the warmed allocator reuses reserved memory. Triton launches also use driver APIs, so runtime `cudaLaunchKernel` counts alone are not total kernel counts.

Hybrid does not launch a separate classifier or a new light-expert kernel. Heavy down and direct combine execute serially on the same stream. Grouped also serializes down then combine; this is not evidence of an additional synchronization barrier introduced by hybrid. The different strategy captures are separate executions; aligning their first kernels in a figure does not make their gaps paired measurements.

At T=8, grouped and hybrid peak allocation is 805,801,984 bytes; fused is 805,539,840 bytes: exactly 262,144 bytes less, the A×H BF16 projected buffer. At T=512 the reduction is 16,777,216 bytes; grouped/hybrid peaks are both 836,880,384 bytes. Reserved bytes remain equal within each workload. This directly supports “hybrid avoids some traffic but retains the full reservation.” These allocator measurements are not DRAM traffic counters.

Compiler PTX and TTGIR, plus the CUDA driver occupancy calculator, provide the following static facts for the original configurations:

| Kernel | Registers/thread | Shared bytes/block | Reported spills | Driver max blocks/SM | Theoretical warp occupancy |
|---|---:|---:|---:|---:|---:|
| Gate/up | 56 | 18,432 | 0 | 5 | 41.7% |
| Grouped down / heavy down | 41 | 10,240 | 0 | 9 | 75.0% |
| Grouped combine | 34 | 0 | 0 | 12 | 100.0% |
| Hybrid / uniform direct combine | 48 | 512 | 0 | 10 | 83.3% |
| Diagnostic split GEMV | 48 | 512 | 0 | 10 | 83.3% |

All use 128 threads/block and three compiler pipeline stages. [Resource artifacts](../profiling/resource-limits/resources.json) include the loaded-kernel handles' calculated limits and compiler layouts. The [CUDA occupancy API](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__OCCUPANCY.html) calculates maximum resident blocks given a kernel, thread count and shared-memory requirement; it does not measure active warps. Thus GEMV's higher ceiling than grouped down cannot explain away its lower measured performance. Finite grid size, execution duration, instruction dependencies and stalls still matter.

Grouped down PTX contains `mma.sync`; direct GEMV has no matrix instructions and instead contains FP32 arithmetic, shuffles and shared-memory reductions. Static pattern counts include 4 MMA instructions in down, versus 26 shuffle and 7 barrier patterns in direct combine. These are static occurrences, not dynamic executed counts or cycles. No output atomics or local spill loads/stores appear in these compiled kernels. This rejects output atomic contention and observed register spilling as explanations for this build. It does not prove that register pressure, reductions or compiler scheduling are free.

TTGIR records the compiler's thread layouts: for direct combine the blocked layout is sizePerThread `[1,8]`, threadsPerWarp `[8,4]`, warpsPerCTA `[4,1]`, order `[1,0]`; weight columns are contiguous. Matrix paths use dot-operand/MMA layout conversions. Contiguous source access is not a measured coalescing efficiency. Cached compiler debug locations can retain the original checkout path; source-content hashes and bootstrap module checks identify the executed preserved code.

At T=1 the combine grid has only 64 blocks for 24 SMs, with eight expert slots processed serially per block. Grouped down's useful work occupies 8 row tiles ×32 output-column tiles, while its conservative launch includes many empty programs. This establishes different work granularity. It does **not** measure active-SM balance or tail effects. The fixed-assignment and graph controls below constrain the explanation without inventing warp-stall counters.

The [metric dictionary](../profiling/README.md) defines units and collection conditions. No DRAM bytes, L1/L2 hit rates, transaction efficiency, bank conflicts, executed Tensor Core utilization, eligible/active warps, warp stall reasons or achieved occupancy were collected. Device utilization and stream activity are separately labeled proxies. The slow T=512 fused trace is about 96.9% stream-active, while grouped is 78.7%: being busy longer is not evidence of being faster or efficient.

![Observed stream activity, not SM occupancy](../plots/timeline-activity.png)

## 10. Controlled ablations

All comparable variants retain the same hidden tensors, expert weights, routing IDs/weights, BF16 intermediate/output precision, FP32 accumulation and output ownership. The original kernel sources are untouched. `diagnostic_kernels._split_gemv` copies the direct down arithmetic but stores BF16 projected rows; the existing grouped combine consumes them in a separate launch. Thus the fusion control changes the epilogue/storage/launch, rather than replacing the matrix algorithm.

| Experiment | Changed variable | Fixed controls | Result and scope |
|---|---|---|---|
| Grouped down vs split GEMV | Matrix algorithm and its work mapping | Hidden, weights, routes, output dtype and preallocation | GEMV is slower in every tested case across the three eager trials; degree depends strongly on occupancy |
| Split GEMV + combine vs direct fused combine | Projected write/read and separate combine launch | Same GEMV tile/reduction/slot order | Usually small gains; some mixed-case signs vary; not a 10x fusion opportunity |
| Dynamic vs prepared metadata | Route packing/tile metadata recomputation | All compute kernels, values and shapes | Large common overhead; not selective-only classification cost |
| Weighted combine alone | Remove down computation from timed region | Correct precomputed projected rows | Isolates gather/weight/sum; no atomics to remove |
| Fixed assignments with different singleton fractions | Assignment distribution | T, A, H/I/E/top-k, dtype, shared weight tensor | Weight footprint and active experts also change; cannot uniquely attribute curve shape to fragmentation |
| Limited existing parameter sweep | One N/K/warp/stage parameter at a time | Same workload and original math | Some improvement; no optimized replacement or full-block speedup claim |
| Eager vs graph controls | Host submission and replay schedule | Fixed preallocated isolated kernels | Large GEMV and hybrid penalties persist; cache conditions may also change |

Selected **trial-0 event times** (ms) make the matrix/fusion distinction concrete:

| Workload | Grouped down | Split GEMV | GEMV+separate combine | Fused GEMV/combine |
|---|---:|---:|---:|---:|
| T=1 uniform | 0.10957 | 0.14438 | 0.15411 | 0.15104 |
| T=8 balanced, all singletons | 1.16070 | 1.18170 | 1.19757 | 1.18579 |
| T=8 mixed, 32 replaced | 0.75622 | 0.80282 | 0.81357 | 0.81664 |
| T=32 uniform | 1.20218 | 1.81299 | 1.82374 | 1.82170 |
| T=128 balanced | 1.26925 | 6.54797 | 6.65702 | 6.59456 |
| T=512 balanced | 1.40954 | 25.58720 | 25.70650 | 25.40032 |

Across three trials, GEMV/grouped-down ratios are 1.018–1.025 at T=8 balanced, 1.309–1.358 at T=1, and 17.836–18.761 at T=512 balanced. Fusion's separate/fused ratio at T=512 balanced is 1.010–1.013. These compare isolated execution, not serving throughput. Pairing one isolated median from each separately timed function does not produce an additive cost decomposition.

With graphs, T=1 grouped down is 0.044416 ms and split GEMV 0.093824 ms in trial 0. The graph median ratio across trials is 2.112x. At T=512 balanced it is 22.379x. Warm cache and reduced submission overhead change the magnitudes, but not the ordering. At T=8 balanced graph fusion improves its GEMV by only about 0.6%; grouped remains faster. A direct-GEMV fusion benefit therefore exists in some controls without establishing a selective-block benefit.

![Matrix algorithm and fusion controls](../plots/gemv-and-fusion-ablation.png)
![Eager and graph down/combine controls](../plots/graph-controls.png)

Prepared metadata reduces grouped full-block event time by a median factor 2.052 at T=1, 1.378 at T=8 uniform, and 1.283 at T=512 uniform. This comparison removes a shared cost, not an extra hybrid classifier. The original classification is a count lookup and branch inside existing kernels; a standalone mask benchmark cannot be charged to the original algorithm.

Changing only combine N from 32 to 64 gives a median 1.117x isolated hybrid-combine improvement for mixed T=8 (trial range 1.096–1.156), versus just 1.014x for all-singleton T=8. N=16 is substantially worse there; stages 1/2 and eight warps do not produce a universal win. Some small event-time improvements do not agree on wall time. These are diagnostic sensitivity results, not defaults selected on held-out workloads or a claim that the previous strategy was optimal.

![Metadata and parameter sensitivity](../plots/metadata-and-sensitivity.png)

## 11. Analytical performance model

[analytical.py](../analytical.py) exports per-workload estimates to [derived.json](derived.json). These are source-level logical loads and operations, excluding cache reuse, instruction-level duplication, metadata traffic, activation scalar FLOPs and router work unless explicitly named. They are not measured DRAM transactions.

For A assignments and expert occupancies M_e:

```text
Useful down FLOPs = 2 A I H
Useful gate+up FLOPs = 4 A I H
Useful expert-MLP FLOPs = 6 A I H
Grouped row tiles Q = sum_e ceil(M_e / 16)
Nominal padded grouped-down FLOPs = 2 Q * 16 * I * H

One BF16 down matrix W = 2 I H = 4 MiB
Grouped logical down-weight reads = Q W
Uniform-GEMV logical down-weight reads = A W
Selective logical down-weight reads = (Q_heavy + A_light) W

Projected buffer = 2 A H bytes
Projected write+read traffic = 4 A H bytes
Selective logical saving = 4 A_light H bytes
Grouped hidden reads = 2 A I ceil(H/64) bytes
Direct GEMV hidden reads = 2 A I ceil(H/32) bytes
Final output write = 2 T H bytes
```

Gate/up adds two weight matrices per grouped row tile, `2 A H ceil(I/64)` logical input bytes and `2 A I` hidden-store bytes. It remains common to all strategies. The model masks invalid rows; nominal padded dot FLOPs are a separate quantity from useful FLOPs.

For one singleton, avoiding one BF16 output-vector write and read saves 8192 bytes, 0.1953125% of a 4 MiB down matrix. That arithmetic is correct. However, direct combine's N=32 tiles revisit hidden vectors twice as often as grouped N=64 tiles in this logical model: an additional 64 KiB of logical hidden reads per assignment exceeds the 8 KiB output saving. Hidden vectors and outputs may be cached, so this is not evidence of extra DRAM traffic either. The 0.195% comparison is **not** a measured total-memory or latency saving.

At T=512 balanced, each expert has 64 assignments. Grouped uses 256 row tiles and nominally reads 1 GiB of down weights; direct GEMV reads 16 GiB logically, losing up to 16-row intra-tile reuse. Both have 17.18 billion useful down FLOPs. Grouped's 16 MiB projected reservation has 32 MiB logical write/read traffic. Selective threshold=1 saves none of that traffic because there are no singletons. At T=8 balanced, both down algorithms instead have 64 singleton matrices and the same 256 MiB logical down-weight volume; the large-occupancy reuse argument does not explain that case's small difference.

![Logical traffic and effective logical rates](../plots/logical-traffic-and-bandwidth.png)

An empirical 256 MiB copy, counting both read and write, gives 195.81 GB/s. Dense 4096 GEMMs give 6.553 TFLOP/s FP32 and 20.331 TFLOP/s BF16. These are measured reference rates under this laptop's conditions, not vendor theoretical peaks. An idealized envelope uses `max(FLOPs/P, bytes/B)`. With these references, T=512 balanced grouped down+combine predicts 0.845 ms from useful compute and 7.036 ms from logical bytes; measured time is 1.642 ms. Fused predicts 2.622 ms and 90.489 ms, versus 25.400 ms measured. The traffic estimate exceeding measured time by several times is evidence that treating every logical load as DRAM is invalid; cache reuse and the reference workload differ. It is not evidence of impossible hardware bandwidth.

The [cost-estimate records](derived.json) include both terms and actual timing for every isolated workload/trial. Hardware-theoretical times require a trustworthy clock/peak configuration and actual traffic at the relevant memory level; they are not available here. The plotted empirical envelope intentionally permits points above its logical-memory line. It is not a validated hardware-counter roofline and does not uniquely classify the kernels as DRAM-bound. Low arithmetic intensity, loss of grouped reuse, and low useful throughput make memory/instruction/latency effects plausible; their exact split remains unresolved.

![Empirical compute/copy envelope](../plots/empirical-roofline.png)

For the actual implementation, a more useful comparative cost model is:

```text
C = common route preparation + gate/up/activation + common allocation/dispatch
T_grouped ~= C + down_all + combine_simple
T_hybrid  ~= C + down_heavy + combine_direct_or_projected + path overhead
T_uniform ~= C + combine_all_direct

Selective wins only if:
  down_all - down_heavy
    > combine_direct_or_projected - combine_simple + extra path overhead
```

No standalone classifier is added to the original hybrid equation: classification is inline. There is no new compute launch relative to grouped, but neither is a down launch removed in the all-light case. Allocation/host/cache interactions prevent exact equality from separately measured medians. Same-input whole-pipeline comparisons remain the deciding measurement.

The artificial `ideal_precomputed_down_combine` control retains route preparation and gate/up but returns the correct previously computed output for fixed inputs. It eliminates **all** downstream work and is not deployable. Median paired grouped/control speedups are 1.199x at T=1, 1.347x at T=8 balanced, and 1.400x at T=512 balanced. With the Amdahl relation `S=1/(1-f)`, these correspond approximately to removable fractions 17%, 26% and 29%. They are optimistic experimental opportunity estimates, not strict architectural bounds: removing work also changes cache and launch behavior. Singleton-only output-traffic savings target a subset of this opportunity.

Launch references further demonstrate measurement sensitivity: a one-store kernel is 0.21248 ms event / 0.42818 ms wall and an empty event pair 0.016384 / 0.23462 ms in the mixed calibration run. Those are harness/host-condition measurements, not universal CUDA launch constants. Graph controls and profiler durations are needed before attributing a small isolated difference to useful GPU arithmetic.

## 12. Root cause analysis

### Tests of the seven hypotheses

| Hypothesis | Assessment | Evidence and uncertainty |
|---|---|---|
| 1. Intermediate-memory saving is small | Supported as a logical opportunity limit; actual off-chip saving unverified | 8 KiB versus 4 MiB per singleton; same-GEMV fusion usually saves only a little; no DRAM/cache counters |
| 2. Custom matrix computation is less efficient | Strongly supported for this implementation and tested workloads | Same-input GEMV ablation slower; Tensor Core versus FP32 reduction PTX; large-T lost row reuse; graphs retain loss; exact memory/compute/stall split unknown |
| 3. Selective metadata preparation is excessive | Rejected as an extra standalone preparation cost; common metadata is material | Same pack/tile operations and kernel counts; prepared controls show shared overhead; hybrid still adds inline lookups/branches |
| 4. Accumulation adds atomics/synchronization | Output-atomic explanation rejected; local reduction/serialization exists | One writer per output, zero atomics, K reductions and serial eight-slot loop; same-GEMV fusion generally helps slightly; reduction-cycle attribution unavailable |
| 5. Hybrid fragments work | No added launch count versus grouped; work granularity is a plausible contributing limit | 19 vs19 launches, all-light down remains; T=1 has only64 combine blocks; mixed controls/graphs underperform; no active-SM/tail counters to assign causality |
| 6. Too few singleton experts in realistic workloads | Supported for the six available prefill traces only | 0.14–0.81% singleton assignment fraction; real decode and later layers not sampled |
| 7. Avoidable implementation inefficiencies | Supported | General combine penalty with zero singletons, projected allocation retained, conservative grids, fixed tiles, metadata launch chain; sensitivity shows defaults are not optimal |

### Ranked causes, keeping selective and uniform failures distinct

**1. Uniform fusion loses grouped matrix efficiency and reuse at higher occupancies — high confidence, largest measured penalty.** At T=512 balanced, changing grouped down to split GEMV raises isolated trial-0 event time from 1.410 to 25.587 ms. Fusing that GEMV saves about 0.306 ms against separate combination. Source K:105 versus K:172 and compiler MMA/FP32 evidence establish the algorithm change; the 16x logical weight-read ratio explains why applying it to every assignment can be expensive. Whole-block uniform T=512 is roughly 5.36x slower than grouped under uniform routes. This is an implementation/workload mismatch, not proof that every possible extensive fusion is bad. Hardware counters are needed to divide the loss among cache, instruction issue and reduction costs.

**2. Hybrid pays for a general combine path when specialization is inapplicable — high confidence.** At T=512 balanced, the original heavy/down work is unchanged and no intermediate traffic is saved, yet isolated combine increases from about 0.431 to 0.828 ms (three-trial medians). The paired graph down+combine comparison is 1.351 versus 1.776 ms in trial 0, a 0.425 ms penalty. The full stage experiment increases from 5.196 to 5.809 ms in aggregate. These independently timed differences must not be added or treated as an exact attribution, but establish the combine path as a substantial implementation-specific cost. K:171–186 retains expert lookup/conditional behavior; the compiled general kernel carries extra resource requirements even when its direct branch is unused.

**3. The light-expert arithmetic/launch trade does not beat grouped execution reliably — high confidence for this build.** At all-singleton T=8, unfused GEMV is only about 2% slower than grouped down in eager trials, but hybrid retains the empty down launch and combines through the general path. Graph down+combine is still about 3.5% slower for hybrid. At T=1 the direct path is substantially worse under graph replay, despite its higher theoretical occupancy ceiling. Work granularity and FP32 reduction mechanics are real differences; insufficient active SMs, cache behavior or a particular stall reason are not independently measured. More parallel or differently fused designs remain open.

**4. Shared upstream costs and small affected workload fraction dilute any local gain — high confidence, workload-dependent.** Route preparation and gate/up consume most of the unchanged block. Even eliminating all downstream work gives the approximate 1.20–1.40x opportunity estimates above. Real-prefill singleton fractions are under 1%. This constrains this narrow down/output tactic, but does not bound a design that also improves routing, gate/up, scheduling or broader fusion.

**5. The old benchmark conditions made absolute results and small wins unreliable — high confidence for non-reproduction, moderate confidence in exact cause.** The unchanged benchmark becomes much faster under different power/clock conditions. Fixed strategy order and single-seed samples confounded small gains; randomized trials often change their sign. Historical timings remain valid records of that run, but should not be advertised as representative GPU performance or causally corrected with one clock snapshot.

The evidence does not justify ranking “register pressure,” “atomic contention,” “DRAM saturation,” or “low achieved occupancy” as established causes. Spills and output atomics are absent in inspected compiled code. Theoretical occupancy is not achieved occupancy. The two principal numerical issues—scale-sensitive BF16 rounding and ambient-autocast reference behavior—limit correctness claims but do not explain the timed standard-scale performance ordering.

### Answers to the central questions

The proposal's core selective down/combine mechanism is implemented, including actual bypass and heavy-output consumption. Its complete evaluation was not: A100, real decode, later layers, full pretrained layer parity and dynamic hardware counters remain missing or partial. The historical absolute numbers are not reproducible under current conditions. Fusion gives small isolated benefits with the same GEMV, but the current GEMV and selective dispatch do not establish a repeatable full-block win. Some individual small workloads/trials exceed grouped, but none passes the stated >2%-on-both-clocks/all-trials check. Large workloads reliably penalize uniform fusion and often penalize hybrid even without singleton work.

The evidence supports further **research on execution choices**, not treating this implementation as a successful finished optimization. Its shortcomings are partly implementation-specific, partly workload-dependent and partly environment-dependent. The small logical output-traffic opportunity is inherent to this narrow fusion boundary; its measured effect is not a universal limit on MoE fusion or dynamic scheduling. A targeted follow-up is justified only with a stronger baseline, a clearly isolated mechanism, and broader routing coverage.

## 13. Limitations and remaining uncertainties

- One laptop GPU, WSL/desktop scheduling, unlocked clocks and no proven exclusivity; no A100 portability claim. Three seeds share one weight tensor and are not independent hardware sessions.
- Six archived layer-0 prefill traces, synthetic activation/weight replay, and synthetic decode-like token counts. No actual autoregressive decode, multiple-layer routing survey or checkpoint-quality validation.
- Standard-scale correctness passes; scale-4 mathematical tolerance fails. No tolerance was relaxed, and the failed artifact is retained. Other input distributions may expose additional issues.
- No Nsight DRAM/cache/stall/achieved-occupancy metrics. Analytical traffic and empirical roofs cannot establish an exact memory bottleneck or per-cause cycle attribution.
- Eager measurements include host submission gaps. CUDA Graph replay changes cache and submission behavior and does not include route preparation or gate/up in these controls.
- Fixed-assignment singleton sweeps also change active experts and unique weight footprint. They do not causally isolate all fragmentation effects.
- Isolated stages are nonadditive; whole-pipeline medians can even appear smaller than sums of components. Individual exact percentages of slowdown are not assigned where interactions prevent identification.
- Thresholds above 1 are numerically checked, not exhaustively characterized for speed. The limited parameter sweep is not a global optimum search or a tuned production implementation.
- The grouped baseline has visible avoidable inefficiencies and lacks a production-backend comparison. Beating it would not by itself establish state-of-the-art performance.
- The first profiler bookkeeping failure is preserved under `profiling/local`; only completed `local-v2` traces enter figures. Original data were not overwritten. Recorded whole-tree hashes may include unused scripts under development; executed dependencies are explicitly mapped to recoverable Git versions.

## 14. Implications for future PhaseMoE research

No replacement optimization was implemented. The evidence prioritizes these questions:

1. **What is a credible grouped baseline and timing protocol on the intended GPU?** Compare a mature grouped MoE backend with the same math/precision/metadata scope; repeat paired eager and graph measurements under recorded conditions. The current metadata chain, conservative grid and small-M padding make this prerequisite to a strong speedup claim.
2. **Can a small-expert matrix path beat grouped down before fusion?** Hold hidden/weights/output precision fixed, compare useful work at M=1,2,4,8 and retain a separate-versus-fused epilogue control. Compile-time buckets are motivated by fixed-tile sensitivity and low row utilization; extra specializations and dispatch may erase the gain. The current direct reduction is not assumed optimal.
3. **Can the common and larger stages be improved, or a broader fusion boundary help?** Gate/up and metadata dominate many cases; down-only Amdahl estimates motivate exploring a wider boundary. This may increase register/shared-memory demands or lose reuse. Measure complete block cost, not only eliminated intermediates.
4. **Does real decode or another layer actually contain enough suitable work?** Collect many layers, prompts and decode steps, including route transitions and weight-footprint statistics. Existing prefill evidence undermines singleton-only expectations there, but cannot answer decode applicability.
5. **Does persistent/grouped scheduling address a measured scheduling bottleneck?** First obtain per-SM activity, waves/tails and stalls on a profiler-capable system. Conservative empty programs and different work granularity motivate the question; the current timeline does not establish imbalance as a dominant cause. Persistence can add scheduling overhead or reduce occupancy.
6. **Can adaptive selection avoid paying for an inapplicable path?** Zero-singleton hybrid penalties motivate testing decisions that account for applicability, but broader bucketing must include classification, metadata and switching cost. Compare with the best batch-wide choice on unseen traces; do not hide route preparation or tune/test on the same cases.

Each follow-up should state the changed variable, fixed conditions, correctness contract, complete-block metric, and a falsifiable expected outcome. Alternative kernel designs, more extensive fusion, different work mappings and occupancy-aware scheduling remain valid research choices; this investigation selects none as the answer.

## 15. Reproduction instructions and deliverables

The [investigation runbook](../README.md) gives exact commands, expected failures, output-path policy and environment requirements. Run GPU experiments sequentially. Use fresh output directories; scripts refuse to overwrite existing run records. Existing archived results can be analyzed without rerunning GPU work.

Core artifacts:

- [Implementation audit and proposal](../audit/implementation.md), [source/environment inventory](../environment/local.json), and [experiment log](../experiment-log.md).
- [Raw JSON/telemetry](../raw_results), including the intentionally failed scale-4 numerical run and all timing samples.
- [CUDA traces/PTX](../profiling/local-v2), [driver resource ceilings/TTGIR](../profiling/resource-limits), and [metric definitions](../profiling/README.md).
- [13 PNG/PDF figures](../plots), [full-block CSV](full-block-summary.csv), [analytical estimates](derived.json), and [compact trial/error summaries](measurement-summary.json).
- [Evidence integrity/source-history verification](evidence-verification.json) and [requirement completion audit](completion-audit.md).

The root suite passes 72 tests and the preserved historical suite 125 on the local GPU environment; investigation infrastructure passes 41 CPU tests. The historical snapshot verifier checks all 13 files and preserved routing inputs match their source hashes. This is separate from the deliberately failing scaled numerical stress experiment. No claim is made that all mathematical correctness cases passed.

Raw runs record the commit at invocation and LF-normalized source hashes, including uncommitted measurement edits. `verify_evidence.py` maps executed dependencies to exact recoverable commits, verifies conserved assignments, sample counts/summary arithmetic and expected failures, and checks that original source was preserved. The final documentation commit need not equal a raw run's starting HEAD. Local checks do not substitute for claiming an unobserved remote CI result.
