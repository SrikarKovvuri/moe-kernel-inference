Agent prompt — PhaseMoE occupancy-specialized down projections
Work in SrikarKovvuri/moe-kernel-inference. Read the existing investigation report, implementation audit, and benchmark harness first. Use my local RTX 4060 Laptop GPU. Preserve the original kernels and results.
Research question
For an OLMoE expert receiving exactly \(M\) tokens, does a kernel specialized for that \(M\) outperform our existing grouped down GEMM? Test \(M = 1, 2, 4, 8, 16\). Include 32 and 64 as reference points to see where conventional grouped GEMM pulls ahead, if it does.

Here \(M\) means tokens assigned to one expert, not total tokens in the inference batch. Each expert has its own BF16 down-projection weights. The operation is:
For each expert e in the group:
    H_e [M, 1024] × W_down_e [1024, 2048] → Z_e [M, 2048]

For example, a bucket with 16 experts at M=2 contains 16 independent [2,1024] × [1024,2048] problems. Execute those problems together in one kernel launch. The two token rows within an expert share weights; different experts have different weights.
1. Establish a fair baseline
- Reproduce the existing grouped-down timing and original singleton GEMV timing before introducing new kernels.
- Use the original grouped Triton kernel as the historical baseline. Also tune a grouped GEMM baseline fairly, so we can tell whether a win comes from specialization or simply from improving on the original fixed tile configuration. Include a mature grouped backend if one is available locally and supports a comparable input layout and precision.
- Give each implementation identical hidden activations, weights, routes, BF16 outputs, and preallocated output storage. Check results against an independent reference before timing.
- Time down projection alone first. Supply prepared metadata to all implementations and state what preparation is excluded. Keep fusion, weighted combine, multiple streams, and persistent scheduling outside this first comparison.
2. Build and compare specialized kernels
Use Triton initially. Compile variants with \(M\) known at compile time. Reuse one implementation across sizes where that makes sense.
- \(M=1\) — Try a grouped GEMV designed for singleton experts. Compare it with both the original direct GEMV and grouped GEMM. The previous direct GEMV already lost narrowly on the all-singleton workload, so simply reproducing it is a control.
- \(M=2,4,8\) — Test whether a small-\(M\) implementation can load a tile of expert weights and reuse it across the expert’s token rows. Compare this against a tuned tl.dot implementation. In particular, check whether processing two or four rows together beats running independent GEMVs.
- \(M=16\) — Compare specialization against the grouped baseline where a 16-row tile can already be full. This is an informative control even if specialization gives no benefit.
- \(M=32,64\) — Measure grouped execution and the relevant candidate variants as crossover checks. A separate hand-written kernel for every size is optional.
Use a bounded, documented tuning budget. Record tile dimensions, warp counts, and the winning configuration. A valid result is that grouped GEMM wins at every size.
3. Separate expert size from total GPU workload
For each \(M\), test 1, 8, 32, and 64 active experts where feasible. A singleton kernel processing one expert can behave very differently from the same kernel processing 64 independent experts.

Also include this fixed-work comparison. Every row has 64 token–expert assignments and the same useful down-projection FLOPs:
Tokens per expert	Active experts
1	64
2	32
4	16
8	8
16	4


Label these as synthetic down-projection microbenchmarks. The number of distinct expert weight matrices changes across rows, so report that alongside latency. The fairest speedup comparison is always specialized vs. grouped within the same row.
4. Measure repeatable wins
Warm up compilation and autotuning, randomize execution order, and use paired trials on identical inputs. Reuse the prior investigation’s timing methodology where practical. Report median latency in microseconds, speedup over each baseline, and variation across trials. Record laptop clock and power conditions. For very short kernels, include CUDA Graph replay as a separate control for host launch overhead.

Report when a difference is too small or unstable to call. Distinguish measured timings from explanations inferred from source or compiler output.
5. Test whether bucketing actually pays off
Only if a specialized kernel wins repeatably in isolation, run a small mixed-workload experiment:
1. Run one tuned grouped GEMM across all experts.
2. Using precomputed buckets, send winning sizes to their specialized kernels and everything else to grouped GEMM. Include every launch in the timing.
3. Repeat with bucket construction and dispatch included. Use the same routes and outputs. Include a workload where no experts qualify, plus representative mixed routes from the existing investigation.
This separates three questions: Is the kernel faster? Does splitting the work preserve its advantage? Does the advantage survive the cost of figuring out where to send each expert? If the isolated kernels don’t win, finish with that finding and skip the dispatcher.
Deliverable
Leave reproducible scripts, correctness checks, raw measurements, and a short report. Lead with one table containing tokens per expert, active experts, grouped baseline latency, best specialized latency, speedup, and winner. Add one plot showing how speedup changes with tokens per expert.

Finish with a plain-English answer: “On the RTX 4060, specialize these sizes under these conditions; use grouped GEMM for the rest.” If the evidence supports no specialization, say so directly. The result we need is a measured boundary we can use to make the next design decision.