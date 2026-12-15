# PhaseMoE: Comprehensive Implementation Audit and Performance Investigation

## 1. Objective

We are working on PhaseMoE, a research project investigating whether heterogeneous expert workloads in Mixture-of-Experts inference benefit from heterogeneous GPU execution strategies.

Our initial optimization attempted to selectively fuse the down projection and weighted output accumulation for lightly loaded experts, particularly singleton experts. However, preliminary results indicated that this implementation did not consistently outperform conventional grouped GEMM.

Your task is to conduct a comprehensive investigation into the existing implementation and determine precisely why the initial optimization underperformed.

**Do not implement a new optimization or fundamentally redesign the system yet.** This is an investigation and characterization phase. We want to establish a complete understanding of the existing implementation, its execution behavior, its bottlenecks, and the underlying reasons for its performance before deciding on our next optimization.

Do not assume that the previous implementation is correct, that the benchmarks are reliable, or that our existing explanations for the slowdown are accurate. Independently verify everything.

## 2. Original Research Proposal

Our original project proposal was:

> We will investigate whether fusion decisions made per expert can improve MoE inference beyond selecting a single execution strategy for an entire batch. Using an OLMoE layer on an NVIDIA A100 in BF16, we will implement a Triton output-combination kernel that directly computes down projections for lightly loaded experts while consuming grouped-GEMM outputs for heavily loaded experts. We will initially target singleton experts, then evaluate broader occupancy thresholds. Our evaluation will compare grouped, uniformly fused, and selectively fused execution across prefill, decode, and real routing traces, measuring complete layer latency, resource usage, metadata overhead, and numerical correctness.

Use this proposal as the source of truth when auditing the existing implementation.

## 3. Architectural Background

Our target architecture is OLMoE, with the following expected configuration:

- Hidden dimension: 2048
- Expert intermediate dimension: 1024
- Number of experts per MoE layer: 64
- Number of activated experts per token: 8
- Precision: BF16
- Initial scope: single-GPU MoE layer execution

Verify these dimensions against the actual model configuration and repository.

Each expert performs:

```python
gate = silu(x @ W_gate)
up = x @ W_up
h = gate * up
z = h @ W_down
```

The final MoE output for each token is the sum of its selected experts' outputs, weighted by the corresponding routing probabilities.

The original optimization specifically targets the down projection and subsequent weighted output accumulation. It does not modify expert routing, expert weights, or the mathematical computation of the MoE layer.

## 4. Phase A: Comprehensive Repository Audit

Before running experiments, inspect the entire existing repository.

Understand all relevant source files, kernels, benchmark scripts, routing implementations, configuration files, tests, and previous experimental results.

Construct a complete execution flow for each implemented execution strategy.

### A.1 Grouped baseline

Determine:

- How tokens are routed to experts.
- How tokens are sorted, grouped, or padded.
- How expert metadata is generated.
- How gate and up projections are executed.
- How SwiGLU is computed.
- How grouped down GEMM is executed.
- Where intermediate tensors are materialized.
- How routing weights are applied.
- How expert outputs are accumulated into final token outputs.
- How many GPU kernels are launched.
- Whether grouped GEMM is implemented using Triton, CUDA, PyTorch, or another backend.

Identify whether this baseline is genuinely optimized or whether it contains avoidable inefficiencies.

### A.2 Selectively fused implementation

Determine:

- How singleton and lightly loaded experts are identified.
- Whether singleton experts actually bypass grouped down GEMM.
- Whether the baseline down projection is accidentally executed for experts whose down projections are subsequently recomputed.
- Whether the custom output-combination kernel directly computes singleton down projections.
- Whether routing-weight multiplication and accumulation occur inside this kernel.
- Whether outputs from heavily loaded experts are consumed by the same combination kernel.
- Whether intermediate output buffers are still allocated or unnecessarily populated.
- Whether the implementation introduces additional synchronization, copies, allocations, or CPU-GPU communication.

Inspect the actual Triton kernels in detail.

For each kernel, document:

- Grid configuration.
- Program ID mapping.
- Tile dimensions.
- Number of warps.
- Pipeline stages.
- Tensor layouts and strides.
- Memory access patterns.
- Reduction strategy.
- Accumulation precision.
- Atomic operations, if applicable.
- Work assignment across thread blocks.
- Handling of irregular expert token counts.
- Potential redundant computation or memory access.

Do not merely summarize the code. Explain what the GPU is actually being instructed to execute.

### A.3 Uniformly fused implementation

Determine whether a uniformly fused execution strategy exists.

If it exists, audit its implementation and execution flow.

If it does not exist, document this as a missing experimental baseline. Implement a faithful reference version only if it is necessary to evaluate the original proposal, and clearly separate this from the original implementation.

### A.4 Proposal compliance

Produce a table containing every requirement from the original research proposal and its implementation status.

Classify each requirement as:

- Fully implemented and verified.
- Partially implemented.
- Implemented but potentially incorrect.
- Missing.
- Unable to verify.

Include exact source file names, function names, and line references supporting every conclusion.

## 5. Phase B: Numerical Correctness

Before drawing any performance conclusions, verify that all execution strategies compute equivalent outputs.

Use an independent PyTorch reference implementation of the OLMoE layer.

Ensure that all compared implementations use identical:

- Input tensors.
- Expert weights.
- Routing assignments.
- Routing probabilities.
- Expert token counts.
- Precision and accumulation settings, where applicable.

Evaluate correctness across:

- All singleton experts.
- No singleton experts.
- Mixed singleton and heavily loaded experts.
- Uniform expert distributions.
- Highly skewed expert distributions.
- Empty experts.
- Different total token counts.
- Real routing traces, if available.

Report:

- Maximum absolute error.
- Mean absolute error.
- Relative error.
- Output similarity.
- NaN or infinity occurrences.
- Nondeterministic differences across repeated executions.

Investigate any significant numerical discrepancies before proceeding.

Do not assume that BF16 floating-point differences are automatically acceptable. Establish reasonable tolerances and explain them.

## 6. Phase C: Reproduce Existing Performance Results

Reproduce the original benchmarks before changing the implementation.

Document the complete experimental environment:

- GPU model and architecture.
- Number of SMs.
- GPU memory capacity.
- Relevant cache and shared-memory capacities.
- Driver version.
- CUDA version.
- PyTorch version.
- Triton version.
- GPU clock and power conditions, where accessible.
- Available profiling tools.
- Whether other workloads are sharing the GPU.

The original proposal targets an NVIDIA A100. Use an A100 if available.

If it is unavailable, use the available GPU, explicitly document the hardware difference, and do not generalize hardware-specific findings to an A100 without supporting evidence.

Use rigorous benchmarking methodology:

- Warm up all kernels.
- Exclude JIT compilation and autotuning from steady-state measurements.
- Separately report cold-start overhead when relevant.
- Use CUDA events for GPU execution latency.
- Use synchronized wall-clock measurements for complete end-to-end latency.
- Use sufficient repetitions to obtain stable results.
- Report median, mean, standard deviation, and relevant latency percentiles.
- Keep workload inputs identical across execution strategies.
- Avoid measuring profiler overhead as ordinary execution latency.
- Document whether CUDA Graphs are enabled.
- Document whether tensors and weights are already resident in GPU memory.

First reproduce the previous reported slowdown or lack of speedup.

If the previous results cannot be reproduced, investigate the discrepancy rather than forcing the experiments to match our expectations.

## 7. Phase D: Workload Characterization

We want to understand the actual workloads introduced by MoE routing.

Characterize expert occupancy, defined here as the number of tokens assigned to an expert during an inference iteration.

Do not confuse expert occupancy with GPU occupancy, which refers to active warps relative to hardware limits.

### D.1 Synthetic workloads

Generate controlled routing distributions covering:

- Uniform expert utilization.
- All active experts receiving one token.
- Predominantly singleton experts.
- Predominantly heavily loaded experts.
- Mixed light and heavy experts.
- Highly skewed expert workloads.
- Long-tailed distributions.
- Different numbers of active experts.

Where possible, preserve the OLMoE constraint that each token is assigned to eight distinct experts.

Clearly distinguish synthetic mathematical stress tests from realistic routing distributions.

Sweep total token counts such as:

- 1, 2, 4, 8, 16, 32
- 64, 128, 256, 512
- 1024 and larger workloads where feasible

Construct additional controlled experiments that vary the fraction of expert assignments belonging to singleton experts while keeping the total number of token-expert assignments fixed.

### D.2 Real routing traces

If real OLMoE routing traces are available, analyze them.

If they are not available and model access is feasible, collect representative routing traces from real inference workloads.

Capture:

- Prefill iterations.
- Low-concurrency decode.
- High-concurrency decode.
- Different prompt lengths.
- Different batch sizes.
- Different MoE layers.

Report:

- Number of active experts.
- Number and percentage of singleton experts.
- Percentage of token-expert assignments belonging to singleton experts.
- Mean and median tokens per expert.
- Maximum expert occupancy.
- Expert occupancy variance.
- Distribution skew.
- Variation across layers and inference iterations.

Determine whether singleton experts are sufficiently prevalent in realistic workloads for the original optimization to have meaningful opportunities.

## 8. Phase E: Complete Layer Latency Breakdown

Profile the complete MoE execution pipeline.

Measure the latency of each relevant stage independently:

1. Router computation.
2. Expert assignment and token sorting.
3. Token dispatch and gathering.
4. Gate projection.
5. Up projection.
6. SwiGLU activation.
7. Singleton detection.
8. Metadata construction.
9. Grouped down projection.
10. Specialized singleton down projection, if separately measurable.
11. Routing-weight multiplication.
12. Output accumulation.
13. Tensor allocations and copies.
14. Synchronization and kernel launch overhead.

Some operations may be fused or overlap. In those cases, report their combined timing and explain why they cannot be directly separated without instrumentation or controlled variants.

Do not fabricate independent timings for operations that cannot be isolated.

Produce comparative latency breakdowns for grouped, uniformly fused, and selectively fused execution.

Identify:

- Which stages become faster.
- Which stages become slower.
- Which stages are unchanged.
- Which new overheads are introduced.
- Whether the implementation reduces the actual number of kernel launches.
- Whether the implementation reduces complete layer latency rather than merely one kernel's latency.

Account for overlap between GPU operations where applicable.

## 9. Phase F: GPU Execution Timeline

Use NVIDIA Nsight Systems, if available, to analyze the execution timeline.

Investigate:

- Kernel launch sequences.
- CPU-GPU synchronization.
- Gaps between GPU kernels.
- GPU idle periods.
- Host-side dispatch overhead.
- Tensor allocation overhead.
- Device-to-device transfers.
- Unexpected host-to-device or device-to-host transfers.
- Whether supposedly asynchronous operations cause synchronization.
- Whether the hybrid execution path introduces additional launches.
- Whether alternative execution paths are serialized unnecessarily.

Collect representative traces for:

- A singleton-heavy decode workload.
- A mixed expert workload.
- A heavy-expert prefill workload.

Compare the original grouped and selectively fused implementations.

Include annotated timelines or screenshots highlighting the relevant differences.

If Nsight Systems is unavailable, document why and use the best available alternative, such as PyTorch Profiler and CUDA event instrumentation.

Do not claim that unavailable profiling data was collected.

## 10. Phase G: Detailed GPU Kernel Profiling

Use NVIDIA Nsight Compute, where available, to profile the critical kernels.

In particular, compare the baseline grouped down GEMM against the custom fused singleton execution path.

Collect relevant hardware metrics, depending on the GPU architecture and available profiler counters.

### G.1 Memory behavior

Investigate:

- DRAM bytes read and written.
- Achieved DRAM bandwidth.
- L1 and L2 cache hit rates.
- Global memory access efficiency.
- Memory transaction counts.
- Coalescing efficiency.
- Shared-memory utilization.
- Shared-memory bank conflicts.
- Redundant weight loads.
- Intermediate activation traffic.

Determine whether the custom fused implementation actually reduces off-chip memory traffic.

### G.2 Compute behavior

Investigate:

- Achieved FLOP throughput.
- Tensor Core utilization.
- CUDA core utilization.
- Executed instructions.
- Useful versus padded computation.
- Reduction overhead.
- Arithmetic intensity.
- Instruction mix.

Determine whether the fused singleton path uses Tensor Cores, CUDA cores, or a combination.

Determine whether it sacrifices matrix multiplication efficiency relative to grouped GEMM.

### G.3 Parallelism and scheduling

Investigate:

- Achieved GPU occupancy.
- Theoretical GPU occupancy.
- Active warps.
- Eligible warps.
- Active SMs, where measurable.
- Number of launched thread blocks.
- Register usage.
- Register spilling.
- Shared-memory consumption.
- Warp stall reasons.
- Load imbalance.
- Tail effects and partially utilized execution waves.

Determine whether the custom kernel exposes sufficient parallelism to utilize the GPU effectively.

### G.4 Synchronization and accumulation

If applicable, investigate:

- Atomic operation counts.
- Atomic contention.
- Synchronization overhead.
- Cross-thread reductions.
- Cross-warp communication.
- Output ownership strategies.

Determine how these operations affect performance.

For every collected metric, record its definition, units, measurement conditions, and relevance to the suspected bottleneck.

Do not infer a root cause from a single utilization percentage.

## 11. Phase H: Test Our Existing Hypotheses

We currently have several hypotheses about why the original optimization failed.

These are hypotheses, not established findings. Experimentally validate or reject each one.

### Hypothesis 1: Intermediate memory savings are insignificant

For a singleton OLMoE expert, the down projection has approximately 4 MiB of BF16 weights.

The output vector contains 2048 BF16 elements, meaning that eliminating one intermediate write and read saves approximately 8 KiB of logical memory traffic.

This is approximately 0.195% of the down-projection weight size.

Investigate whether this theoretical comparison accurately reflects measured hardware behavior.

Account for:

- Cache residency.
- Repeated weight accesses.
- Actual intermediate tensor precision.
- Memory transactions.
- Grouped execution behavior.
- Intermediate outputs that may remain in cache.
- Additional traffic introduced by the fused implementation.

Determine how much memory traffic fusion actually eliminates.

### Hypothesis 2: The custom matrix multiplication is less efficient

The custom singleton kernel may execute the down projection less efficiently than the baseline grouped GEMM.

Investigate whether this is caused by:

- Poor memory access patterns.
- Inefficient tile configurations.
- Insufficient parallelism.
- Lack of Tensor Core utilization.
- Inefficient reductions.
- Register pressure.
- Poor compiler-generated code.
- Redundant computation.

### Hypothesis 3: Selective execution introduces excessive metadata overhead

Classifying experts and constructing execution metadata may consume more time than fusion saves.

Measure classification, sorting, index construction, allocation, synchronization, and dispatch overhead separately.

### Hypothesis 4: The fused kernel introduces accumulation overhead

Directly accumulating expert outputs may introduce atomics, synchronization, serialization, or expensive reductions.

Identify whether these costs exist in the actual implementation and quantify them.

### Hypothesis 5: The hybrid execution path fragments GPU work

Separating singleton and non-singleton experts may reduce the amount of work available to each kernel.

Investigate whether the separate execution paths introduce:

- Underutilized SMs.
- Additional kernel launches.
- Poor scheduling efficiency.
- Reduced batching opportunities.
- Increased tail effects.

### Hypothesis 6: Singleton experts are not sufficiently prevalent

Even if the singleton execution path is faster in isolation, the optimization may rarely apply to a sufficiently large fraction of realistic expert workloads.

Test whether realistic routing traces support this explanation.

### Hypothesis 7: The implementation contains avoidable inefficiencies

Investigate whether implementation mistakes, unnecessary tensor operations, redundant computation, inappropriate memory layouts, or inefficient Triton code are responsible for the observed results.

Distinguish these from fundamental limitations of selective fusion.

You may identify additional hypotheses during the investigation. Document and test them when supported by evidence.

## 12. Phase I: Controlled Ablation Experiments

Conduct controlled experiments that isolate individual design decisions.

Where necessary, implement minimal experimental variants. These variants are permitted for diagnostic purposes but must not become an unrelated optimization effort.

### I.1 Isolate matrix multiplication efficiency

Compare:

- Baseline grouped down GEMM.
- Custom singleton GEMV without output-combination fusion.

Use identical inputs, weights, outputs, and precision.

Determine whether the custom matrix multiplication itself is responsible for the slowdown.

### I.2 Isolate the value of fusion

Compare:

- Custom singleton GEMV followed by separate weighted combination.
- The same custom singleton GEMV fused with weighted combination.

Keep the underlying matrix multiplication strategy as similar as possible.

Determine the actual incremental benefit or cost of fusion.

### I.3 Isolate metadata overhead

Compare:

- Dynamically generated routing and singleton metadata.
- Equivalent precomputed metadata.
- Kernel-only execution with metadata already available.

Determine how much runtime overhead is attributable to metadata preparation.

### I.4 Isolate accumulation overhead

Where applicable, compare the existing accumulation mechanism with diagnostic variants that isolate:

- Atomic operations.
- Reductions.
- Intermediate output storage.
- Output ownership.

Preserve mathematical correctness when reporting comparable performance.

### I.5 Isolate workload fragmentation

Compare performance as the fraction of singleton experts increases while controlling the total workload.

Determine whether splitting expert execution into multiple paths introduces significant inefficiency.

### I.6 Characterize kernel sensitivity

Perform a limited diagnostic sweep over relevant existing kernel parameters, such as:

- Tile dimensions.
- Number of warps.
- Number of pipeline stages.
- Reduction block sizes.

The goal is to determine whether the original implementation is fundamentally inefficient or merely poorly configured.

Do not prematurely develop a new bucketed kernel architecture.

For every ablation, clearly specify:

- What variable changes.
- What variables remain fixed.
- What hypothesis is being tested.
- What the results demonstrate.
- What conclusions cannot be drawn.

## 13. Phase J: Analytical Performance Model

Construct a simple analytical model explaining the original optimization's performance.

For each relevant workload, estimate:

- Useful FLOPs.
- Logical weight traffic.
- Logical activation traffic.
- Intermediate output traffic.
- Arithmetic intensity.
- Theoretical compute-bound execution time.
- Theoretical memory-bound execution time.
- Kernel launch overhead.
- Metadata overhead.

Use a roofline-style analysis to determine whether execution is likely to be memory-bound, compute-bound, latency-bound, or limited by insufficient parallelism.

Compare analytical predictions with actual profiler measurements.

Explain any significant discrepancies.

Construct a cost model for selective fusion:

```text
T_selective =
    T_classification
  + T_metadata
  + T_grouped_heavy
  + T_fused_singleton_and_combine
  + T_additional_overhead
```

Compare against:

```text
T_grouped =
    T_grouped_down
  + T_weighted_combine
  + T_baseline_overhead
```

Include common upstream stages when calculating complete MoE layer latency.

Determine under what conditions selective fusion could theoretically outperform grouped execution.

If possible, estimate the maximum achievable layer-level speedup using Amdahl's law.

Avoid presenting the analytical model as more precise than the underlying measurements justify.

## 14. Phase K: Root Cause Analysis

This is the most important deliverable.

At the end of the investigation, produce an evidence-backed explanation of why the original implementation underperformed.

Do not simply provide a list of possible reasons.

For each identified cause, provide:

- The suspected mechanism.
- Supporting measurements.
- Relevant source code.
- Relevant profiler metrics.
- Controlled ablation results.
- Estimated contribution to the slowdown, where quantifiable.
- Confidence level.
- Remaining uncertainties.

Distinguish between:

1. Fundamental limitations of the proposed optimization.
2. Implementation-specific inefficiencies.
3. Workload-dependent limitations.
4. Hardware-specific limitations.
5. Benchmarking artifacts.

Rank the bottlenecks by their measured impact when the evidence permits.

If multiple bottlenecks interact or cannot be independently quantified, explain this explicitly instead of inventing a precise attribution.

Answer these central questions:

- Was the original proposal correctly implemented?
- Were the previous performance measurements reliable?
- Does selective fusion provide any measurable benefit in isolation?
- Does the custom singleton matrix multiplication underperform grouped GEMM?
- Does the optimization address a meaningful portion of total layer latency?
- Are the limitations fundamental or potentially fixable?
- Under what workloads, if any, does selective fusion outperform the grouped baseline?
- Is further investment in this approach justified?

## 15. Phase L: Inform Future Research Directions

Our potential subsequent research directions include:

### Compile-time bucketed kernels

Compile specialized kernels with different configurations for different expert token counts.

### Persistent grouped execution

Investigate persistent thread-block execution and alternative scheduling strategies for heterogeneous expert workloads.

### Adaptive workload bucketing

Dynamically decide how to partition experts and which execution strategies to use, accounting for specialization benefits and dispatch overhead.

Do not implement these approaches during this investigation.

Instead, use the profiling results to identify which observations motivate or undermine each potential direction.

For example:

- If small expert workloads suffer from inefficient tile utilization, explain how bucketed kernels might address that.
- If execution exhibits significant load imbalance or tail effects, explain whether persistent scheduling is worth investigating.
- If workload distributions vary substantially across iterations, explain whether adaptive dispatch could be useful.
- If specialization overhead dominates, explain why more elaborate bucketing may be counterproductive.

Do not assume that any of these future approaches will work.

Produce a prioritized list of experimentally supported research questions that we should investigate next.

## 16. Required Deliverables

Create a well-organized investigation directory within the repository.

Preserve the original implementation and clearly separate diagnostic code from production code.

A suggested structure is:

```text
investigation/
    README.md
    environment/
    audit/
    correctness/
    benchmarks/
    profiling/
        nsys/
        ncu/
    ablations/
    raw_results/
    plots/
    reports/
```

Deliver the following:

### Implementation audit

A comprehensive document describing the original implementation, its execution flow, correctness, and compliance with the research proposal.

### Reproducible experimental scripts

All scripts needed to reproduce the benchmarks, profiling runs, correctness tests, and ablations.

### Raw results

Machine-readable CSV or JSON files containing experimental measurements.

Do not provide only aggregated results or screenshots.

### GPU profiling artifacts

Relevant Nsight Systems traces, Nsight Compute reports, and other available profiling outputs.

### Visualizations

Generate clear plots covering:

- Expert occupancy distributions.
- End-to-end latency across workloads.
- Speedup relative to grouped GEMM.
- Complete layer latency breakdowns.
- Singleton prevalence versus speedup.
- Matrix multiplication efficiency.
- Memory bandwidth and traffic.
- GPU utilization.
- Metadata overhead.
- Ablation results.
- Roofline analysis, where supported.

Label all axes, units, experimental configurations, and baselines.

### Final investigation report

Write a comprehensive Markdown report containing:

1. Executive summary.
2. Research question.
3. Implementation audit.
4. Experimental environment.
5. Numerical correctness.
6. Benchmark methodology.
7. Workload characterization.
8. Complete layer performance.
9. GPU kernel profiling.
10. Controlled ablations.
11. Analytical performance model.
12. Root cause analysis.
13. Limitations and remaining uncertainties.
14. Implications for future PhaseMoE research.
15. Reproduction instructions.

Make the report technically rigorous but educational. We should be able to use it to independently understand every important GPU execution behavior and derive subsequent optimizations ourselves.

## 17. Operating Instructions

- Start by inspecting the repository and available experimental environment.
- Establish a clear investigation plan based on what actually exists.
- Reuse existing infrastructure where appropriate.
- Preserve the original implementation and previously collected data.
- Do not overwrite existing benchmark results.
- Make minimal, clearly documented changes when necessary for instrumentation or diagnostic ablations.
- Keep correctness and performance investigations separate.
- Do not introduce unrelated optimizations.
- Do not silently change precision, model dimensions, routing behavior, or benchmark conditions.
- Do not install system-level dependencies, change privileged GPU settings, or incur paid compute costs without authorization.
- If a profiler or GPU is unavailable, continue with feasible alternatives and document the limitation.
- Never fabricate benchmark measurements, profiler metrics, experimental results, or source-code findings.
- Explicitly distinguish measured facts, analytical estimates, hypotheses, and interpretations.
- Prioritize experiments that establish causality over collecting large amounts of redundant data.
- Maintain a running experiment log recording commands, configurations, results, and conclusions.
- Record exact repository commits and environment configurations for reproducibility.
- Use version-controlled changes so diagnostic experiments can be reviewed independently.

The investigation is not complete merely because benchmark plots have been produced.

It is complete when we have a defensible, reproducible, evidence-backed explanation of the original optimization's performance and a clear understanding of what the results imply for our next research direction.

**Our goal is not simply to make PhaseMoE faster. Our immediate goal is to understand precisely why it is not faster.**