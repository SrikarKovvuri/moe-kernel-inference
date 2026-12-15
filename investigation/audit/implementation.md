# Implementation audit

## Scope and source identity

The investigated implementation is the byte-preserved first kernel revision
`386b9ce9bc902cd4dbbde7d5fe28eeaa535ae446`, recovered under
`approach_1_individual_kernel_fusion/src/phasemoe/`. Below, `K` denotes
[`triton_backend.py`](../../approach_1_individual_kernel_fusion/src/phasemoe/triton_backend.py),
`R` denotes [`routing.py`](../../approach_1_individual_kernel_fusion/src/phasemoe/routing.py),
`B` denotes [`benchmark.py`](../../approach_1_individual_kernel_fusion/src/phasemoe/benchmark.py),
and `P` denotes [`reference.py`](../../approach_1_individual_kernel_fusion/src/phasemoe/reference.py).
Line numbers refer to those preserved files. The root `src/phasemoe/grouped.py`
is a later baseline-only extraction, not the implementation of selective fusion.

The new supplied proposal is authoritative: A100, BF16, selective down/combine,
initial singleton threshold, grouped/uniform/selective comparisons, prefill,
decode, real traces, full-layer latency/resources/metadata/correctness. Earlier
repository plans mention L40S/A6000; that inconsistency is documented, not silently
resolved by treating either GPU as an A100. The user authorized the local GPU.

## Data contract and complete execution flows

Configuration (`config.py:7-26`): H=2048, I=1024, E=64, top-k=8. Inputs X[T,H],
weights gate/up[E,H,I], down[E,I,H], IDs and routing weights[T,8]. All expert
weight tensors total 768 MiB in BF16. Weights are contiguous, with output columns
contiguous inside each matrix. Expert assignments A=T*8 can exceed T.

1. **Routing is supplied, not computed inside any Triton backend.** `R:74-98`
   makes CPU normal logits, softmax over all 64 experts, then top-8 (or a cyclic
   balanced control). No post-top-k renormalization by default. Synthetic routes
   are not measured pretrained-router distributions. `R:16-35` checks unique IDs,
   bounds, shapes and nonnegative finite weights outside benchmark timing.
2. **Pack/metadata (`R:57-71`, `K:203-206`).** Stable argsort flattens assignments
   by expert. Scatter constructs the inverse permutation; scatter-add counts
   assignments; cumsum constructs offsets. Counts are converted into ceil(M/16)
   tile counts and cumulatively summed. These are PyTorch CUDA operations, not
   a custom persistent scheduler. Token activations are not separately copied
   into a packed X: gate/up gathers X using sorted assignment indices.
3. **Gate/up/SwiGLU (`K:55-102`, `209-232`).** A grouped Triton launch gathers X,
   performs both projections using `tl.dot`, rounds each projection to BF16,
   computes SiLU and multiplication in FP32, then stores hidden[A,I] in BF16.
4. **Grouped mode (`K:311-328`).** Threshold is forced to zero; `_down` computes
   every active expert and stores projected[A,H]. `_combine` reads each selected
   projected row, multiplies its routing weight, accumulates eight contributions
   in FP32, and stores the token output once in BF16.
5. **Selective mode.** `_down` checks `stop-start > threshold` (`K:123`); light
   experts' programs do not execute dot products or stores. `_combine`
   (`K:171-186`) computes their down projections directly and reads the already
   computed rows for heavy experts. No deliberate double down computation exists.
6. **Uniform fusion.** `strategy='fused'` skips the entire `_down` launch
   (`K:315-317`); all down projections are chunked matrix-vector reductions inside
   `_combine`. Passing hidden as the unused Projected pointer is safe only because
   the compile-time ALL_FUSED branch never reads Projected. Uniform fusion already
   exists; no replacement implementation is required for the audit.

There are three main compute launches in grouped and selective modes, two in
uniform fusion, plus the same route-packing and tile-metadata operations. The
actual total CUDA launch count depends on PyTorch implementation and input size;
timeline measurements, rather than a guessed constant, must establish it.

## What each GPU program does

| Kernel | Grid / program ownership | Work and data movement |
|---|---|---|
| `_gate_up`, K:55 | `(ceil(A/16)+E-1, ceil(I/64))`; pid0 chooses expert and 16-row tile, pid1 chooses 64 columns | `_expert_tile` scans E cumulative tile ends per program, finds expert, gathers X rows, loops H in chunks of 32; two FP32 dot accumulators, then activation and hidden store |
| `_down`, K:105 | `(ceil(A/16)+E-1, ceil(H/64))`; same row ownership | Loops I in chunks of 32 with BF16 loads and FP32 dot accumulation; computes 16x64 output tile, masks row/column tails; skips light experts in selective mode |
| `_combine`, K:146 | `(T, ceil(H/32))`; one token and 32 output columns per program | Serial loop over 8 routing slots; light/all-fused branch loops I in chunks of 128, loads [128,32] weight tile, multiplies FP32 hidden values, reduces K, rounds projection to BF16, then weights and sums; heavy branch loads projected rows |

Defaults (`K:24-40`): four warps; grouped M/N/K=16/64/32, combine N/K=32/128.
No `num_stages` is passed: the installed Triton compiler default applies and is
recorded from compiled metadata rather than assumed. Runtime specialization uses
H/I/E/top-k/config/threshold and ALL_FUSED as compile-time constants; expert counts
are device runtime data. Programs do not dynamically change launch geometry.

`_expert_tile` (`K:44-52`) loads all padded cumulative ends, reduces comparisons,
then loads offsets. Launch capacity is a conservative upper bound, so excess
programs exit. Even skipped experts incur tile lookup and branch work. For tiny
M, grouped dot tiles still have a nominal 16-row shape; masks prevent invalid
loads/stores but do not automatically replace matrix instructions with smaller ones.

The weight column dimension is contiguous, permitting coalesced accesses across
columns. The exact thread/register layout is compiler-generated; source shape
alone cannot establish achieved coalescing, cache hit rates or bank conflicts.
For each assignment the fused path logically visits the expert's full down matrix.
For each 16-row tile grouped execution logically visits the matrix once, potentially
sharing weights among those rows. Logical loads are not equivalent to DRAM bytes.

The custom GEMV source has multiplication and `tl.sum`, not `tl.dot`. Compiler PTX
will be inspected to verify the resulting instruction classes. Tensor Core absence
in that path is distinct from low Tensor Core utilization in a measured workload.

There are **no output atomics** (`K:166-191`): one writer owns each output element.
There are local K reductions and a dependency chain across eight selected slots.
Compiler artifacts can reveal shuffle/shared-memory reductions and register count;
actual stalls and achieved occupancy need hardware counters.

## Allocation, synchronization and integration limits

`K:238` allocates the full A-by-H projected buffer in hybrid mode even when every
expert is light. Skipped rows are uninitialized; `_combine` must never read them.
This is testable with NaN-poisoned storage. Uniform fusion eliminates this buffer;
hybrid only avoids stores/loads of light rows, not the reservation itself.

All paths allocate packed indices, counts, offsets, tile ends, hidden and output.
The CUDA caching allocator often serves allocations without a fresh driver
allocation; record both reserved and active bytes, and timeline actual cudaMalloc.
Do not equate a Python `torch.empty` with a GPU kernel or a synchronous allocation.

The steady-state kernel path has no `.item()`, `.cpu()`, host count copies or
explicit synchronization. Python uses shape metadata only. Validation (`P:41`),
reference execution (`P:59/75`) and occupancy analysis (`R:101`) can synchronize;
the old benchmark runs those before timing (`B:149-178`). `B:92-133` explicitly
synchronizes at sample boundaries. Timeline evidence must distinguish these.

The historical oracle/reference do not disable caller autocast. Root revision
`aec5555` fixes that in the root package; historical files remain unchanged. The
audit uses an independent reference with autocast disabled and records a diagnostic
of this caller-context limitation. Neither GPU entrypoint fully validates public
shape/value contracts; callers must invoke validation before timing, as documented.

## Benchmark audit

Original `B:145-213`: seeds routes=0, weights=1, inputs=2, identical regenerations
per backend; BF16 compared to an FP32 expert-loop reference. `B:92` warms 20 times,
records 100 paired event/wall samples, excludes first compile/correctness, and
includes eager allocations/dispatch. CUDA-event elapsed time may include host
submission gaps. No CUDA Graphs in this initial snapshot. No random backend order,
independent trial uncertainty, stddev, continuous telemetry or source-content
hashes in the original harness. The investigation supplies these separately.

The original 60-case artifact is complete and its recorded source revision matches
the preserved package. Previous P8/210 MHz SM/405 MHz memory/15 W diagnostic is
material; it is not continuous evidence that every sample ran at those clocks.
Current root baseline timings were collected later under different conditions and
cannot be used as a before/after optimization comparison. Existing p10-p90 bands
describe samples, not statistical confidence across independent runs.

The grouped baseline is a genuine device-grouped Triton implementation, not the
PyTorch expert loop. It is **not established as optimized**: fixed tiles, repeated
expert scans, excess programs, multiple metadata operations, shared gate/up cost,
and no production backend comparison leave substantial confounders.

## Repository coverage

Root config/routing/reference/grouped are the conservative baseline. Root benchmark
and profiling measure only that baseline; plots validate schema/config before
rendering latency/occupancy. Root tests cover tails/dtypes/routing/CLI plus the
autocast regression. Root shell runner orchestrates baseline tests and 18 cases;
Slurm is an unexecuted template. Report-building code formats historical baseline
evidence and does not execute kernels. Requirements pin the available Linux stack.
Approach 1's three test files are the preserved original suite; they do not measure
hardware causes or validate real full-model generation. The source-manifest
verifier proves byte identity, not numerical correctness. CI checks CPU correctness
and skips CUDA cases; a green CI job is not GPU performance evidence.

Historical graph/tuning/pretrained experiments at `905a50c` were removed from the
active root by the midpoint restructure. The audit preserves available route inputs
and reviews their provenance rather than restoring later optimizations. Those
six captures are layer-0 prefill only; replay with random weights is not checkpoint
quality validation. Full-model BF16 weights exceed local 8 GiB VRAM before KV cache.

## Proposal compliance before new experiments

Statuses below refer to the original implementation; new verification is recorded
in the final report and raw results, rather than retroactively changing this audit.

| Requirement | Status | Evidence / gap |
|---|---|---|
| OLMoE H/I/E/top-k and BF16 | Fully implemented and verified structurally | config.py:7; K:194-200; model configuration check recorded separately |
| Per-expert fusion decisions | Fully implemented structurally; numerical verification pending audit runs | K:123,171-186,283 |
| Direct singleton down projection + weighted accumulation | Fully implemented structurally | K:172-191 |
| Heavy grouped outputs consumed in same combine | Fully implemented structurally | K:184-190 |
| Singleton then broader thresholds | Partially implemented | K:288,302; tests/test_triton.py:20 includes 0/1/2/4; optimality unproven |
| Grouped, uniform, selective comparison | Fully implemented structurally | K:289,300; B:227-234; original 60-case artifact |
| A100 evaluation | Missing | Archived GPU is RTX 4060 Laptop; local substituted with explicit permission |
| Single-GPU execution | Fully implemented | K:194-200; no expert parallelism across devices |
| Real prefill and decode benchmarks | Partially implemented / missing decode | B:182-183 labels flattened tokens; archived traces layer-0 prefill; no generation in initial code |
| Real routing traces | Partially implemented | Six archived layer-0 prefill captures at 905a50c; initial B:149 uses synthetic only |
| Complete MoE layer latency | Partially implemented | B:187-194 excludes router; attention/norm also excluded; measures full expert block |
| Resource usage | Partially implemented | B:175-176,212 peak allocation; no hardware counters |
| Metadata overhead | Partially implemented | Included in default K:310; `prepared` enables diagnostic exclusion, no original isolated attribution |
| Numerical correctness | Implemented but audit verification required | P:59/75/97; original tests cover dtype/tails; ambient autocast caveat |
| Benefit beyond batch-wide selection | Unable to verify as a general claim | Hybrid-versus-grouped/fused measured; fixed order and constrained hardware; no robust general speedup established |

“Structurally” means inspected source supports the behavior; it does not substitute
for independent correctness, timeline, or performance evidence collected next.
