# Run 2: Frost vs Colonels vs CuTeDSL on independent H100s

Kernel-level evidence for choosing a vLLM MoE backend on H100 (BF16 routed experts, decode
batch sizes 1 to 32). Same timing protocol as Srikar's validation and run 1: CUDA-graph replay,
arms shuffled every round, a 256 MB L2 flush before every sample, event and wall clocks, five
held-out routing groups of 50 rounds. "Accept" means at least 1.05x on both clocks in every group.

All numbers come from `summary.md` and `summary.json` (generated) and the raw per-card files in
`fi-*/` and `trace-fi/`. The figures are in `figures/`.

## What ran

| job | cards | content |
|---|---|---|
| `fi-small-1..4` | 4 distinct H100 SXM (UUIDs in `summary.md`) | OLMoE, Qwen3-30B-A3B, Qwen3.5 shapes, T = 1 to 32 |
| `fi-large-1..2` | 2 more distinct H100s | Mixtral 8x7B and DeepSeek-V3 shapes, T = 1 to 32 |
| `trace-fi` | 1 H100 | Nsight Systems timelines and Nsight Compute counters |
| `smoke2` | 1 H100 | Harness check; not used in the tables |

Arms, all on FlashInfer 0.7.8rc3 with the pinned vLLM 349acd67:

- `cutedsl` is vLLM's current H100 default, and `cutedsl_fused_finalize` is its atomic-combine variant.
- `colonels` is the catalogue as shipped. `colonels_gemv` and `colonels_tc` restrict it to one kernel family, and `colonels_copy` adds the output copy vLLM's experts interface needs.
- `frost` is Frost low-latency with `max_num_tokens=8`.

The scenarios were uniform routing, real Qwen3.5 decode routes (from Srikar's capture), controlled expert sharing, a 100-replay determinism test, and FP32-reference error.

Cost: about $8.50 of the $15 budget (Modal metered $21.18 before, $29.50 after; covered by credits).

## Findings

**1. Colonels' lead over CuTeDSL replicates.** On four new cards it accepts on 4/4 at T = 1 and 2 for every
small shape (1.14x to 1.18x), and at 4/4 for Qwen3/Qwen3.5 at T = 4. DeepSeek-V3 accepts 2/2 at T = 1 and 2.
Mixtral is about 1.05x and fails. The Qwen3 T = 8 loss in run 1 is now explained (finding 4).

**2. Frost matches Colonels where the gains are, and is deterministic.**

- Frost against Colonels on the same card, per shape and batch size:

  | shape | T = 1 | T = 2 | T = 4 | T = 8 |
  |---|---|---|---|---|
  | OLMoE | 0.99 | 0.97 | 0.99 | 0.75 |
  | Qwen3 | 1.01 | 0.97 | 0.93 | 0.95 |
  | Qwen3.5 | 1.00 | 1.00 | 1.00 | 1.02 |
  | DeepSeek-V3 | 1.00 | 1.00 | 0.97 | 0.94 |
  | Mixtral | 0.99 | 0.82 | 0.81 | 0.52 |

- Against CuTeDSL, Frost accepts at T = 1 for every small shape (4/4 cards) and DeepSeek-V3 (2/2). It also accepts at T = 2 for Qwen3 and Qwen3.5, and at T = 4 for Qwen3.5.
- It is bit-identical over 6,400/6,400 repeated replays. Colonels was identical in 0/9,600, and CuTeDSL with the deterministic finalize in 9,600/9,600.
- Its FP32-reference error is 0.0037 to 0.0038, about the same as CuTeDSL's 0.003. Colonels' is 0.015 to 0.020, four to five times higher, because its BF16 atomic combine rounds each route's contribution into the output.
- Frost refuses T > 8 by design.
- **Frost already ships in FlashInfer 0.7.6.post1**, the version vLLM main pins. Its backend directory is byte-identical to 0.7.8rc3. Colonels needs FlashInfer 0.7.8, which is not yet released.

**3. Frost has almost no headroom at T = 1 to 2. At T = 4 to 8 it loses because it streams every route's weights.**

- At T = 1 the GPU-only spans (Nsight Systems) are almost identical. On Qwen3.5, Frost takes 22.9 µs, Colonels 22.5 µs, and reading the same 50 MB cold takes about 22 µs. On OLMoE, Frost takes 38.2 µs and Colonels 37.9 µs. Fusing Frost's two kernels into one would save under 2%.
- At T = 8, on OLMoE with 8 tokens over 16 experts, Frost moves 798 MB from DRAM at 3.0 TB/s. That equals all 64 routes, against 201 MB of distinct weights; CuTeDSL reads 209 MB. Colonels' GEMV is the same at 800 MB.
- Frost's FMA (CUDA-core) path is running at peak bandwidth, so swapping in tensor cores would not help. The headroom is entirely redundant traffic: at T = 8, Frost runs at 0.75x of Colonels' speed on OLMoE and 0.52x on Mixtral.
- Smaller experts partly hide this through L2. On Qwen3.5, Colonels' GEMV fetches only 104 MB from DRAM in the same case, but it is still about twice as slow as grouped kernels, because each route re-reads its expert through L2.

**4. Colonels' weak point is tactic selection, not missing weight reuse.**

- Its tensor-core path does reuse weights. In the expert-sharing sweep, its cost tracks distinct experts like CuTeDSL's, while GEMV and Frost track routes (`figures/overlap_sweep.png`).
- The autotuner times tactics on routing with no shared experts, then fixes one per batch size for the CUDA graph. On Qwen3 at T = 8, two cards chose GEMV and lost to CuTeDSL (0.92x and 0.93x), while two chose tensor cores and won (1.08x).
- On real Qwen3.5 routes at T = 8, Colonels always ran GEMV. Forcing tensor cores was 7% faster on ordinary steps and 40% faster on step-1 batches, which use about 30 distinct experts instead of 54.
- The output copy costs a constant 1.5 µs: 3.5% to 5% at T = 1 and under 1% from T = 8.

**5. Weight reuse is a real but bounded opportunity.** With 8 tokens on Qwen3.5 sharing 8 experts, the best
existing arm takes 35 µs against a 22 µs read-once floor. At 16 distinct experts the gap is 37%, at 32 it is 18%, and with no sharing it is 6%. Typical real decode batches at T = 8 use 54 of 64 possible experts, which leaves about 5% to 8%. Step-1-like batches, smaller expert counts and larger T are where reuse pays.

**6. Measurement note.** The paired protocol synchronizes before each sample, so its event clock includes the
CPU's graph-launch latency, which depends on the host. These hosts added about 4 µs to every arm compared with run 1 and the smoke card, where the router timing was identical. Ratios are therefore slightly conservative, and absolute headroom uses the Nsight GPU-only spans.

## Recommendation

- **Integrate Frost first.** Make it an opt-in vLLM experts backend for T up to 2, or up to 4 for shapes with I of 768 or less, with CuTeDSL as the fallback above that.   It needs no FlashInfer bump, is deterministic and as accurate as the current default, and gains 9% to 18% on the expert block at T = 1 to 2 for small-expert models and 9% for DeepSeek-V3 at T = 1. That is within 0% to 5% of what Colonels gives in that range.
- **Add Colonels later, opt-in only.** Wait until FlashInfer 0.7.8 is stable, then restrict GEMV to small T or tune on realistic routing. It adds 3% to 9% over CuTeDSL at T = 8 to 32, but is nondeterministic and less precise.

Original-kernel opportunities, in order of value:

1. **A deterministic, reuse-aware low-latency MoE kernel for T up to 32.** Stream each distinct expert's weights once and apply them to every token routed to it, with Frost's ordered FP32 combine. It should cost the same as GEMV at T = 1, and its cost would track distinct experts rather than routes. The measured upside is 0% at T = 1, 5% to 8% on typical T = 8 routing, and 20% to 40% in high-sharing batches. It would replace two backends (Frost for small T, a grouped kernel for larger T) with one.
2. **A small upstream fix for Colonels' tuning:** tune on routing with realistic sharing, or choose GEMV versus tensor cores from the number of distinct experts at run time.

## Caveats

- These results are kernel-level only. There is no end-to-end serving or accuracy evaluation yet; upstream will ask for both.
- Weights are synthetic, normal(0, 0.02). Real weights should not change timing for these memory-bound kernels.
- Frost was measured on FlashInfer 0.7.8rc3. Its 0.7.6.post1 code is identical, but it was not timed there.
- On DeepSeek-V3, Frost ran in a second batch beside its own CuTeDSL (`cutedsl#b1`), so Frost against Colonels there crosses batches on the same card.
- Mixtral has no Nsight Compute rows: the 8@16 case cannot exist with eight experts. `trace.py` now skips such cases.

## Reproduce

From the repository root on branch `david`:

```bash
python -m h100_profiling.extract_routes                 # bundles real routes (already committed)
modal deploy -m h100_profiling.modal_app
H100_RUN=run2 modal run -m h100_profiling.modal_app --plan smoke2   # warms and saves the compile cache
H100_RUN=run2 python -m h100_profiling.modal_app run2              # six independent cards (Modal's Python)
H100_RUN=run2 python -m h100_profiling.modal_app trace2            # Nsight
modal volume get h100-moe-profiling-out run2 h100_profiling/results/
python -m h100_profiling.analyze_run2 h100_profiling/results/run2 > h100_profiling/results/run2/summary.md
python -m h100_profiling.plot_run2 h100_profiling/results/run2
```

The raw Nsight reports (`*.nsys-rep`, `*.ncu-rep`) are gitignored. They remain on the Modal volume under
`run2/trace-fi/`.
