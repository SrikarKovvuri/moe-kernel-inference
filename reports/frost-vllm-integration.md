# Integrating FlashInfer Frost into vLLM on H100

**Findings, design and implementation**

December 15, 2026 · branch `david` · status: backend built and measured end to end on one H100; upstreaming is next

This document is written to be self-contained. A person or another model should be able to read it, without the conversation that produced it, and understand, reproduce or upstream the backend. It covers what we measured, what we read in the source code at pinned revisions, which design we chose and why, how it is implemented, how it was validated, and what remains.

Every claim is labeled by how we know it:

- **Measured**: from our H100 runs (run1–run3, feas1, hybrid1, cutoffs1, e2e1–e2e4, num1). Raw data is in [`h100_profiling/results/`](../h100_profiling/results/).
- **Read in source**: read directly in vLLM `349acd674cd14ca3e41774ebf9e6b134bb35bd07`, FlashInfer `0.7.6.post1` (also cross-checked against `0.7.8rc3`), or our two patches against them.
- **Estimated**: derived by arithmetic from measured or published numbers. The method is stated.
- **Unverified**: plausible but not yet checked. Each one is listed in [section 12](#12-what-is-verified-and-what-is-not).

---

## 0. Summary

**What was built:** an opt-in vLLM MoE backend, `--moe-backend flashinfer_frost`, for BF16 models on one H100 (SM90).
- Batches of up to a per-model cutoff run FlashInfer's **Frost** low-latency kernels. Every larger batch, including prefill, runs vLLM's default SM90 **CuTeDSL** experts unchanged.
- Both read **one copy** of the expert weights: the interleaved `[up 32 | gate 32 | …]` layout that vLLM already builds for CuTeDSL. A small FlashInfer patch (`gated_weight_group_size`) lets Frost read it in place.
- Nothing is converted at run time, Frost writes vLLM's output buffer in place, and no weights are duplicated.

**End-to-end result (measured, [section 2.13](#213-end-to-end-through-vllm-e2e1), [section 2.15](#215-olmoe-with-recorded-and-pinned-tactics-e2e2) and [section 2.16](#216-qwen35-end-to-end-e2e3-e2e4)):** on one H100, in vLLM's production CUDA-graph mode, for three pretrained models:
- **OLMoE** decodes **1.059× faster per token at batch 1** when each deployment autotunes (11 pairs, all between 1.048 and 1.064), and **1.065×** with pinned tactics. e2e1's first, smaller run gave 1.056×.
- **Qwen3-30B-A3B** decodes **1.070× and 1.069× faster at batches 1 and 2**, with every pair between 1.066 and 1.076.
- **Qwen3.5-35B-A3B** decodes **1.066× and 1.076× faster at batches 1 and 2**, with every pair between 1.060 and 1.086.
- Those speedups shorten inter-token latency by 5.6% (OLMoE, autotuned), 6.5% (Qwen3), and 6.3% and 7.5% (Qwen3.5).
- Larger batches and prefill are unchanged, and the KV cache and peak memory are identical in every model. Qwen3's GSM8K score holds: 96.0% stock, 96.8% Frost (McNemar p = 0.69).
- The time saved per token matches the layer-level predictions: OLMoE 0.089 ms (0.11 predicted), Qwen3 0.288 ms (0.28), and Qwen3.5 0.236 and 0.337 ms (0.21 and 0.31).

**Correctness (measured, [section 2.14](#214-the-qwen3-divergence-traced-to-rounding-num1)):** e2e1's one unexplained greedy divergence, a 3-nat swing on Qwen3, is ordinary rounding at a near-tie. Frost on CuTeDSL's weights is bitwise identical to stock Frost on all 5,088 recorded calls, and vLLM's wrapper adds nothing. Frost's error against float64 sits between CuTeDSL's and Triton's. It diverges from stock on as many prompts as Triton does, with tail rates within the pre-set 2× of Triton's.

**Why Frost for small batches:**
- In layer benchmarks, Frost's expert block is **1.14–1.18× faster than CuTeDSL at 1 token** on OLMoE, Qwen3-30B-A3B and Qwen3.5-35B-A3B shapes, passing the 5% test on all four cards. It is 1.09× faster on DeepSeek-V3 at 1 token (2 of 2 cards). (measured, §2.3)
- It is **bitwise deterministic**: 6,400 of 6,400 replays were identical. Its error against an FP32 reference is 0.0037–0.0038, close to CuTeDSL's 0.003. (measured, §2.4)
- It ships in **FlashInfer 0.7.6.post1, the version vLLM pins**. Reading CuTeDSL's layout needs our patch on top. (read in source)
- Colonels matches Frost at 1–2 tokens. But it is nondeterministic (0 of 9,600 identical replays) and needs FlashInfer ≥ 0.7.8rc1, which is not yet a stable release.

**Why CuTeDSL above the cutoff, with one shared copy:**
- Frost rejects batches larger than 8 tokens, so a second kernel must serve the rest. That kernel has to read the same weights: two copies of Qwen3-30B-A3B's experts would take about 116 GB, more than an 80 GB H100 holds (estimate, §1).
- **Design A, Frost + CUTLASS, was built first and dropped.** CUTLASS already uses Frost's own `[up; gate]` layout. But run3 measured its expert block **5–29% slower than CuTeDSL at prefill sizes** (1,024–8,192 tokens), and **not bitwise deterministic** ([section 2.9](#29-run3-one-card-decode-through-prefill)).
- With the FlashInfer patch, Frost on CuTeDSL's weights is **bitwise identical** to stock Frost across every tactic, allocates nothing, and has no measurable cost with the tactic pinned ([section 2.10](#210-shared-weights-frost-reading-cutedsls-layout-feasibility-run), [section 2.11](#211-the-reworked-backend-on-one-h100-tests-and-same-tactic-parity-hybrid1)).
- So above the cutoff the backend is exactly today's default: same kernels, same prefill speed, same determinism. Timed through vLLM, it matches CuTeDSL from 16 to 8,192 tokens and adds no overhead over the raw Frost kernel ([section 2.12](#212-cutoffs-from-the-backend-itself-cutoffs1)).

**Cutoffs (measured, §2.12):** OLMoE 1, Qwen3-30B-A3B 2 and Qwen3.5-35B-A3B 3 tokens. Each is the largest batch up to which Frost beat CuTeDSL by at least 5% at every size and in every group, across repeated runs. Other expert shapes, such as DeepSeek-V3's and Mixtral's, get 0 and run CuTeDSL throughout. `VLLM_FLASHINFER_FROST_MAX_TOKENS` overrides the cutoff (0–8).

**Status:** the vLLM change is on branch `phasemoe/frost-cutedsl-349acd6` and the FlashInfer change on `frost-gated-weight-group` (from 0.7.6.post1). Both branches are local, and both are exported as [`frost_integration/vllm-flashinfer-frost.patch`](../frost_integration/vllm-flashinfer-frost.patch) and [`frost_integration/flashinfer-frost-gated-weight-group.patch`](../frost_integration/flashinfer-frost-gated-weight-group.patch). On one H100, FlashInfer's tests pass 45 of 45, and vLLM's backend, selection and CuTeDSL tests pass 45 of 45, 70 of 70 and 35 of 35 (measured, §2.10–2.11). Design A stays on `phasemoe/frost-349acd6` for reference.

**What's left ([section 11](#11-status-and-remaining-work)):** the FlashInfer pull request is the critical path. vLLM pins FlashInfer 0.7.6.post1, and on unpatched FlashInfer the backend can't be selected. So the vLLM pull request can merge only after FlashInfer ships the change and vLLM bumps its pin. Also remaining: a vLLM warmup fix for mid-inference compiles after an autotune-cache hit (§2.15), and three unexplained observations listed in §12.

---

## 1. Background

### Glossary

| Term | Meaning here |
|---|---|
| **T** | Tokens in the MoE layer call. During decode, T equals the batch size; during prefill, it can be thousands. |
| **E, k** | Number of routed experts, and experts per token (top-k). |
| **H, I** | Hidden size, and per-expert intermediate size. |
| **FC1 / FC2** | The expert's two matrix multiplies: `w13` (gate and up, `[2I, H]`) and `w2` (down, `[H, I]`). |
| **SwiGLU** | `silu(gate) * up`. vLLM calls it `MoEActivation.SILU`. |
| **Route** | One (token, expert) pair. T tokens with top-k produce T·k routes. |
| **Distinct experts** | The number of unique experts across a batch. A kernel that reads each expert once moves bytes ∝ distinct experts; a kernel that reads per route moves bytes ∝ T·k. |
| **Tactic** | One kernel variant (tile shape, split) that an autotuner can choose. |
| **Cutoff** | The largest T that the backend runs on Frost; larger batches run CuTeDSL. |
| **Backend oracle** | vLLM code that picks the MoE kernel class at model load time. |
| **Modular experts** | vLLM's standard experts interface. It receives `topk_ids` and `topk_weights` and writes into a caller-provided `output` buffer. |
| **CUDA graph** | A recording of GPU launches that is replayed without running Python. vLLM records one graph per padded batch size. |

### Shapes and models

| Shape key | Model | E | k | H | I | Layers | Routed-expert bytes (BF16) | Fits one H100 in BF16? |
|---|---|---|---|---|---|---|---|---|
| `olmoe` | OLMoE-1B-7B | 64 | 8 | 2048 | 1024 | 16 | 12.9 GB (est.) | Yes, easily |
| `qwen3` | Qwen3-30B-A3B | 128 | 8 | 2048 | 768 | 48 | 58.0 GB (est.) | Yes, with about 10–15 GB left for KV cache |
| `qwen35` | Qwen3.5-35B-A3B | 256 | 8 | 2048 | 512 | 40 | 64.4 GB (est.) | Yes at 0.945 of memory, with about 487k KV-cache tokens (measured, §2.16) |
| `mixtral` | Mixtral-8x7B | 8 | 2 | 4096 | 14336 | 32 | 90.2 GB (est.) | No |
| `dsv3` | DeepSeek-V3 | 256 | 8 | 7168 | 2048 | 61 | ≫ 80 GB | No |

Bytes are estimated as layers × E × 3·H·I × 2 bytes. **End-to-end work on one H100 therefore used OLMoE, Qwen3-30B-A3B and Qwen3.5-35B-A3B** (§2.13, §2.16). Mixtral and DeepSeek-V3 are covered only by layer-level benchmarks.

---

## 2. Evidence

### 2.1 Method

All numbers use Srikar's protocol, adopted in run1 and run2 so results can join the PhaseMoE report:
- CUDA-graph replay, with arms shuffled every round.
- A 256 MB L2 flush before every sample, so weights come from HBM as they would in a real model.
- GPU-event and synchronized wall clocks, five held-out routing groups × 50 rounds.
- A speedup is "accepted" only if it is ≥ 1.05× on both clocks in every group.

The timed region is the **routed expert block** with precomputed routing; the router GEMM is excluded. The event clock includes graph-launch latency (about 4 µs on run2 hosts), so ratios are slightly conservative. Run2 ran on four independent H100s for the small shapes and two for the large ones, using FlashInfer 0.7.8rc3. Full data: [run2 README](../h100_profiling/results/run2/README.md), [run2 summary](../h100_profiling/results/run2/summary.md), [run1 summary](../h100_profiling/results/run1/summary.md).

### 2.2 Expert block latency, µs (run2, median across cards)

| Shape | T | Floor | CuTeDSL (vLLM default) | Colonels | Frost |
|---|---|---|---|---|---|
| olmoe | 1 | 38.4 | 53.5 | 46.3 | 46.8 |
| olmoe | 2 | 65.5 | 84.8 | 74.9 | 77.4 |
| olmoe | 4 | 116.6 | 142.4 | 135.1 | 136.8 |
| olmoe | 8 | 177.4 | 207.6 | 188.2 | 255.1 |
| qwen3 | 1 | 30.2 | 45.0 | 39.4 | 39.1 |
| qwen3 | 2 | 53.1 | 71.8 | 62.2 | 64.1 |
| qwen3 | 4 | 99.5 | 119.2 | 107.3 | 114.8 |
| qwen3 | 8 | 160.3 | 191.1 | 190.4 | 200.4 |
| qwen35 | 1 | 22.1 | 36.2 | 30.8 | 30.8 |
| qwen35 | 2 | 37.4 | 53.5 | 45.6 | 45.8 |
| qwen35 | 4 | 67.3 | 87.4 | 76.8 | 76.8 |
| qwen35 | 8 | 123.3 | 153.4 | 141.5 | 138.3 |
| dsv3 | 1 | 228.8 | 260.7 | 239.3 | 238.4 |
| dsv3 | 2 | 446.2 | 494.8 | 463.0 | 461.0 |
| mixtral | 1 | 228.8 | 252.8 | 240.0 | 241.1 |
| mixtral | 2 | 366.1 | 380.3 | 352.2 | 429.5 |

"Floor" is the time to read every distinct active expert once at the measured cold-read bandwidth. Nothing reading BF16 weights can go below it.

### 2.3 Same-card speedups (run2, median event-clock ratio; cards passing the 5% test in brackets)

| Shape | Frost vs CuTeDSL, T1 / T2 / T4 / T8 | Frost vs Colonels, T1 / T2 / T4 / T8 |
|---|---|---|
| olmoe | **1.142 [4/4]** / 1.087 [0/4] / 1.041 / 0.814 | 0.993 / 0.967 / 0.988 / 0.750 |
| qwen3 | **1.147 [4/4]** / **1.124 [4/4]** / 1.038 / 0.937 | 1.009 / 0.974 / 0.933 / 0.950 |
| qwen35 | **1.175 [4/4]** / **1.170 [4/4]** / **1.139 [4/4]** / 1.085 [3/4] | 1.003 / 0.995 / 0.997 / 1.020 |
| dsv3 | **1.094 [2/2]** / 1.073 [0/2] / 1.028 / 0.970 | 1.004 / 1.003 / 0.972 / 0.940 |
| mixtral | 1.048 / 0.886 / 0.834 / 0.552 | 0.994 / 0.821 / 0.806 / 0.524 |

![Speedup vs CuTeDSL](../h100_profiling/results/run2/figures/speedup_vs_cutedsl.png)

**How to read this:** Frost ties Colonels at 1–2 tokens and beats vLLM's default by 9–18% there. It falls behind as T grows, earliest for Mixtral (8 big experts, so tokens share experts at once) and OLMoE at T8.

### 2.4 Determinism and accuracy (run2)

| Arm | Identical repeated replays | Max relative L2 error vs FP32 reference |
|---|---|---|
| Frost | **6,400 / 6,400** | 0.0037–0.0038 |
| CuTeDSL (vLLM default) | 9,600 / 9,600 | 0.0029–0.0030 |
| CuTeDSL with fused atomic finalize | 1,200 / 9,600 | 0.0045–0.0049 |
| Colonels (any variant) | 0 / 9,600 | 0.0084–0.0197 |
| Triton (shipped) | 8,400 / 8,400 | 0.0044–0.0046 |

Frost combines expert outputs in a fixed order in FP32, which is why it is deterministic. vLLM chose CuTeDSL partly for determinism, so Frost keeps that property; Colonels would not. Run3 adds vLLM's CUTLASS path, design A's fallback: it is **not** deterministic (§2.9).

### 2.5 CUTLASS vs CuTeDSL in vLLM (run1, same card, FlashInfer 0.7.6.post1, µs)

| Shape | T1 CuTeDSL / CUTLASS | T2 | T4 | T8 |
|---|---|---|---|---|
| olmoe | 53.0 / 64.6 (CUTLASS 1.22× slower) | 85.7 / 89.7 (1.05×) | 142.3 / 145.9 (1.03×) | 208.7 / 205.5 (0.98×) |
| qwen3 | 41.5 / 53.6 (1.29×) | 69.2 / 76.5 (1.10×) | 116.4 / 120.4 (1.03×) | 188.0 / 187.6 (1.00×) |
| qwen35 | 36.1 / 52.5 (1.45×) | 54.1 / 64.3 (1.19×) | 88.3 / 94.6 (1.07×) | 154.9 / 152.8 (0.99×) |
| mixtral | 247.4 / 253.7 (1.03×) | 371.9 / 393.9 (1.06×) | 712.0 / 720.4 (1.01×) | 935.6 / 931.8 (1.00×) |
| dsv3 | 262.5 / 261.7 (1.00×) | 498.3 / 491.7 (0.99×) | 951.8 / 929.5 (0.98×) | 1769.5 / 1767.6 (1.00×) |

CUTLASS is the slowest BF16 backend at 1–2 tokens, which is exactly where Frost takes over. By 8 tokens it ties CuTeDSL. Run3 extends this to prefill sizes ([section 2.9](#29-run3-one-card-decode-through-prefill)).

### 2.6 Where Frost should hand off to CUTLASS (estimated before run3)

**Superseded by the same-card measurement in [section 2.9](#29-run3-one-card-decode-through-prefill).** The estimates below landed within about 0.1× of the measured ratios. The two misses that changed the policy: OLMoE's cutoff is 3 rather than 4, and Qwen3.5's is 8.

Before run3 there was no same-card Frost-vs-CUTLASS measurement. The estimate multiplies the same-card ratio Frost/CuTeDSL (run2) by the same-card ratio CuTeDSL/CUTLASS (run1). It mixes two cards and two FlashInfer versions for CuTeDSL; in one cell, run1 showed CuTeDSL 14% slower under 0.7.8rc3 than under 0.7.6.post1. **Treat these numbers as a starting point; run3 confirmed them on one card** ([section 2.9](#29-run3-one-card-decode-through-prefill)).

| Shape | Est. Frost speedup over CUTLASS, T1 / T2 / T4 / T8 | Suggested max Frost T |
|---|---|---|
| olmoe | 1.39 / 1.14 / 1.07 / 0.80 | 4 |
| qwen3 | 1.48 / 1.24 / 1.07 / 0.94 | 4 |
| qwen35 | 1.71 / 1.39 / 1.22 / 1.07 | 4 (possibly 8) |
| dsv3 | 1.09 / 1.06 / 1.00 / 0.97 | 2 |
| mixtral | 1.07 / 0.94 / 0.84 / 0.55 | 1 |

A simple default that reproduces this column: **4 tokens if I ≤ 1024 and E ≥ 64; 2 if I ≤ 2048; otherwise 1**, overridable by an environment variable.

### 2.7 Why Frost slows down as T grows

On H100 for BF16, Frost runs only scalar FMA tactics: two kernels, `fc1` and `fc2`. Each route reads its expert's weights independently.

- **At 1–2 tokens** there is almost no sharing, so per-route reading is free. Frost is essentially at the floor: on Qwen3.5 at T1, Nsight Systems measured 22.85 µs of GPU time for Frost, 22.5 µs for Colonels, and a floor of about 22 µs. (measured)
- **At 8 tokens with sharing** it re-reads shared experts. On OLMoE with 8 tokens over 16 distinct experts, Nsight Compute showed Frost reading **798 MB from DRAM** for 201 MB of unique weights. CuTeDSL read 209 MB. (measured)

This is also the starting point for the research direction in [section 13](#13-research-directions).

### 2.8 Cost of copying the output

vLLM's modular interface hands the kernel an `output` buffer, but Frost allocates its own output tensor, so the backend must copy. Run2 measured the same copy on Colonels (about 1.5 µs): **3.5–5.2% at T1** on the small shapes, 2.0–3.9% at T2, 1.2–1.8% at T4, and about 1% at T8. (measured) The FlashInfer patch in [section 2.10](#210-shared-weights-frost-reading-cutedsls-layout-feasibility-run) removes it: Frost now writes vLLM's buffer in place (§7.3).

### 2.9 Run3: one card, decode through prefill

**Setup (measured):** one H100, the pinned vLLM image (FlashInfer 0.7.6.post1), arms CuTeDSL, CUTLASS and Triton as vLLM builds them, plus Frost through `MoELayer`. T ∈ {1–6, 8, 16, 32, 64, 128, 256, 1024, 4096, 8192}, with Frost only up to 8. Srikar's protocol as in §2.1, uniform routing, FP32 checks at every T. Frost was autotuned per T. Data: [run3 summary](../h100_profiling/results/run3/summary.md), [summary.json](../h100_profiling/results/run3/summary.json), raw `*.json.gz` in [`results/run3/vllm-prefill/`](../h100_profiling/results/run3/vllm-prefill/).

**Frost over CUTLASS** (median event-clock ratio; bold passes the 5% test on both clocks in all five groups):

| Shape | T1 | T2 | T3 | T4 | T5 | T6 | T8 | Cutoff |
|---|---|---|---|---|---|---|---|---|
| olmoe | **1.25** | **1.14** | **1.09** | 1.05 | 0.90 | 0.82 | 0.79 | 3 |
| qwen3 | **1.38** | **1.26** | **1.16** | **1.07** | 1.07 | 0.97 | 0.93 | 4 |
| qwen35 | **1.77** | **1.41** | **1.31** | **1.23** | **1.24** | **1.18** | **1.10** | 8 |

Qwen3 at T5 misses the test only on the worst group's wall clock (1.048). OLMoE at T4 is faster in every group but by only 1.01× in the worst. Qwen3.5 still leads at T8, Frost's largest admitted batch.

**Frost over CuTeDSL (today's default)**, same run: OLMoE 1.14 / 1.08 / 1.02 / 1.04 at T1–4; Qwen3 1.18 / 1.13 / 1.09 / 1.04; Qwen3.5 1.19 / 1.16 / 1.15 / 1.15 (accepted at T1 for OLMoE, T1–2 for Qwen3, T1–4 for Qwen3.5). These agree with run2 (§2.3) within about 0.04.

**Large batches: time relative to CuTeDSL** (above 1 means slower than today's default):

| Shape | Arm | T16–128 | T256 | T1024 | T4096 | T8192 |
|---|---|---|---|---|---|---|
| olmoe | CUTLASS | 0.97–1.00 | 1.04 | 1.12 | 1.20 | **1.29** |
| olmoe | Triton | 0.99–1.01 | 1.01 | 1.11 | 1.34 | **1.43** |
| qwen3 | CUTLASS | 0.97–0.98 | 1.00 | 1.09 | 1.18 | **1.24** |
| qwen3 | Triton | 0.95–0.98 | 0.99 | 1.04 | 1.23 | **1.30** |
| qwen35 | CUTLASS | 0.97–0.99 | 0.98 | 1.05 | 1.14 | **1.20** |
| qwen35 | Triton | 0.95–0.97 | 0.98 | 1.00 | 1.09 | **1.16** |

In absolute terms, CUTLASS adds about 305 µs per layer for Qwen3 at 8,192 tokens. Over 48 layers that is about 15 ms per 8,192-token prefill chunk, and about 2 ms per 1,024-token chunk (estimate, assuming layer times add up end to end). On OLMoE the cost is about 7 ms and 0.7 ms. **Triton is no better a prefill fallback:** it is slower than CUTLASS at 4,096+ tokens on OLMoE and Qwen3.

**Determinism (measured):** CuTeDSL, Triton and Frost replayed bitwise identically at every shape and T (50 of 50). CUTLASS was 0 of 50 at every T ≥ 2 on every shape, and also at T1 on Qwen3.5, with maximum differences of 0.002–0.012. The cause, presumably a tactic-dependent reduction order in the finalize step, is unverified.

**Accuracy (measured):** every arm passed the FP32 check at every T. Worst relative L2: CuTeDSL 0.0030, Frost 0.0038, Triton 0.0046, CUTLASS 0.0050.

**Tactics (measured):** Frost's chosen tactic changes with T on every shape. For example, OLMoE picks `('ffma', 2, 2)` at T1, `('ffma', 1, 1)` at T2–3 and `('ffma', 4, 1)` at T4. This confirms that the autotuning hook (§7.5) must tune every T.

![Run3: speedup over CuTeDSL from 1 to 8,192 tokens](../h100_profiling/results/run3/figures/speedup_vs_cutedsl.png)

**What this means for design A versus today's default:**

| Batch | Design A runs | Compared with CuTeDSL |
|---|---|---|
| T ≤ cutoff | Frost | 2–19% faster; deterministic |
| cutoff < T ≤ 256 | CUTLASS | within ±4% (about 2% faster from 16 to 128); not deterministic |
| T ≥ 1,024 | CUTLASS | 5–29% slower; not deterministic |

**Break-even for total request latency** (estimate): at batch 1, Frost saves about 6.5 µs × 48 ≈ 0.31 ms per Qwen3-30B-A3B decode step and about 5.8 µs × 16 ≈ 0.09 ms per OLMoE step. Design A therefore comes out ahead on total latency after about 6 output tokens for a 1,024-token Qwen3 prompt, about 47 for an 8,192-token prompt, and about 8 and 73 for OLMoE. Time to first token is worse in every case. This holds at batch 1–2 only. With more concurrent requests, decode runs on CUTLASS and the saving disappears, while chunked prefill still pays the penalty.

### 2.10 Shared weights: Frost reading CuTeDSL's layout (feasibility run)

Run3's prefill result moved the plan to **Frost + CuTeDSL with one copy of the weights**. CuTeDSL stays the path for prefill and large batches, and Frost takes small decode batches. That needs Frost to read CuTeDSL's `[up 32 | gate 32 | …]` interleave (§5) in place.

**The FlashInfer change** ([`frost_integration/flashinfer-frost-gated-weight-group.patch`](../frost_integration/flashinfer-frost-gated-weight-group.patch), against 0.7.6.post1):
- A BF16/FP16 weight view may set `gated_weight_group_size` G. FlashInfer already uses this key on its CuTe DSL views.
- Frost's FC1 then maps each warp's logical rows to `row + G·(row // G)`, with the gate G rows after the up row instead of the padded I rows. The mapping is computed once per thread, outside the loop over H.
- Bytes read, coalescing, vector widths and FMA tactics are unchanged. Tensor-core tactics are not offered for grouped views, and the autotuner keys them separately.
- Unannotated views behave exactly as before.
- Finalized BF16/FP16 calls also write `MoEActivationPack.output` in place, which removes vLLM's output copy (§2.8).

**Setup (measured):** one H100, the pinned vLLM image with the patch applied, uniform routing and Srikar's protocol (§2.1). Each arm was autotuned per T. Arms:
- CuTeDSL as vLLM builds it.
- Stock Frost on its own canonical copy.
- Frost registered on the CuTeDSL layer's own `w13`/`w2` tensors.
- The same Frost writing into a caller-owned output buffer.

Data: [feas1 summary](../h100_profiling/results/feas1/summary.md), raw files in [`results/feas1/`](../h100_profiling/results/feas1/).

**Correctness and memory (measured):**
- FlashInfer's tests: 45 of 45 passed, covering the new tests and a regression subset of the existing BF16 suite.
- Forced-tactic comparison: 2,016 of 2,016 outputs bitwise identical to stock Frost (16 tactics × 6 routing cases × 7 token counts × 3 shapes).
- Sharing: the registered tensors are the CuTeDSL layer's own (pointer-equal), and registering them allocated 0 bytes.
- Every arm replayed bitwise identically (50 of 50), and every arm passed the FP32 check.

**Latency against stock Frost (measured):** in 19 of 21 cells, every group on both clocks is within ±2%. Median ratios range from 0.978 to 1.015.

The two misses are OLMoE T5, where the shared-weight arm is 1.5% faster, and Qwen3.5 T1, where it is 2.2% slower on the event clock. The two arms' autotuners picked different tactics in four cells, and both misses are among them. In the 17 cells where they picked the same tactic, every group falls within 0.989–1.016. The misses go in opposite directions. So tuner tie-breaking is the likely cause, not the layout (inference; a forced-same-tactic timing would settle it).

The caller-owned output buffer is within 1% at the median of the same arm without it, and within 2% in every group.

**Against CuTeDSL** (median event-clock ratio; bold passes the 5% test on both clocks in all five groups):

| Shape | T1 | T2 | T3 | T4 | T5 | T6 | T8 |
|---|---|---|---|---|---|---|---|
| olmoe | **1.16** | **1.10** | 1.04 | 1.06 | 0.92 | 0.86 | 0.82 |
| qwen3 | **1.18** | **1.14** | **1.10** | 1.04 | 1.07 | 0.98 | 0.95 |
| qwen35 | **1.17** | **1.19** | **1.15** | **1.15** | 1.12 | **1.14** | **1.10** |

Every cell where stock Frost passed in this run also passes with shared weights. Stock Frost passed OLMoE T1–2, Qwen3 T1–3 and Qwen3.5 T1–4 and T8. The shared-weight arm additionally passed Qwen3.5 T6, but stock Frost missed it by 0.6% on one group's wall clock, so that's noise at the boundary.

Boundary cells also move between runs: run3 accepted OLMoE T1 and Qwen3 T1–2 only. That argues for setting the dispatch cutoffs from several runs, at integration level, as step 5 of the plan intends.

![Feasibility: speedup over CuTeDSL, Frost on its own copy vs on CuTeDSL's weights](../h100_profiling/results/feas1/figures/speedup_vs_cutedsl.png)

**Verdict:** the layout is not a cost. Frost on CuTeDSL's weights keeps stock Frost's speed and bits with no second copy, so the hybrid Frost + CuTeDSL backend can proceed. It keeps CuTeDSL's prefill and large-batch behavior and determinism everywhere. Cost of the run: about 10 minutes of one H100.

### 2.11 The reworked backend on one H100: tests and same-tactic parity (hybrid1)

**Setup (measured):** one H100, the pinned vLLM image with both patches. The job runs vLLM's tests first, then the §2.10 sweep without the output-buffer arm. The sweep adds a pinned scenario: stock Frost and Frost on the CuTeDSL layer's tensors are forced to each tactic either autotuner picked, and timed with the same protocol. Data: [hybrid1 summary](../h100_profiling/results/hybrid1/summary.md), raw files in [`results/hybrid1/`](../h100_profiling/results/hybrid1/).

**vLLM tests (measured):**
- The backend's tests: 45 of 45 pass.
- Backend selection: 70 of 70 pass, including the 8 that fail in CPU-only containers. The 6 skips are ROCm- and XPU-only cases.
- vLLM's existing CuTeDSL SM90 tests: 35 of 35 pass.
- The first run failed 42 backend tests on a test-helper bug. The helper omitted `apply_router_weight_on_input`, which `FusedMoEKernel.apply` requires at the pin. The fix is folded into the vLLM commit, and the rerun is what's reported above.

**Same tactic (measured):** across 27 combinations of shape, T and tactic, the median ratio of stock Frost to Frost on CuTeDSL's weights is 0.994–1.011, with a mean of 1.0008. Every group is within ±2% on both clocks in 24 of the 27.

The three misses are Qwen3.5 T1 (both tactics) and Qwen3.5 T4. Each has one group outside the band, and they go in both directions. These are the shortest kernels, at 30–75 µs.

So the layout has no measurable cost. Any real cost would have to be below about 1%, which is inferred from the medians. The §2.10 Qwen3.5 T1 gap did not reproduce: autotuned this time, the shared-weight arm is 0.2% faster, and the tuners again picked different tactics, this time the other way round.

**Against CuTeDSL, a third run:** both Frost arms pass the 5% test at OLMoE T1, Qwen3 T1–2 and Qwen3.5 T1–4. Those are exactly the cells that passed in all three runs (run3, §2.10, hybrid1), and they match the backend's provisional cutoffs of 1, 2 and 4.

Qwen3.5 T8 passed in two of the three runs. T5 never passed, though, so T8 can't extend a contiguous cutoff. Step 5 still has to confirm the cutoffs with the backend itself, including its dispatch overhead.

**Determinism and accuracy (measured):** every replay was bitwise identical, and all 63 FP32 checks passed. The worst relative L2 was CuTeDSL 0.0030 and 0.0038 for both Frost arms.

Cost: about 12 minutes of one H100 across the job and the test rerun.

### 2.12 Cutoffs from the backend itself (cutoffs1)

**Setup (measured):** one H100 with both patches. The `flashinfer_frost` backend is built by vLLM's oracle exactly like the CuTeDSL arm, with `VLLM_FLASHINFER_FROST_MAX_TOKENS=8` so Frost serves every batch of up to 8 tokens. It is timed in CUDA-graph replay against CuTeDSL, as decode runs in vLLM.

The raw Frost kernel on the same weights serves as the overhead baseline. Qwen3.5 is also timed on recorded decode routing: five held-out groups at decode steps 16, 64 and 128, plus their step-1 batches as a high-overlap group.

A second sweep covers batches past every cutoff: 16, 128, 1,024 and 8,192 tokens. Data: [cutoffs1 summary](../h100_profiling/results/cutoffs1/summary.md), raw files in [`results/cutoffs1/`](../h100_profiling/results/cutoffs1/).

**Integration overhead (measured):** the backend's median time is within 0.995–1.009 of the raw kernel's at every shape and T. So the vLLM wrapper costs nothing measurable in graph replay.

**Large batches (measured):** the backend matches CuTeDSL, with medians of 0.999–1.003 from 16 to 8,192 tokens. One group at OLMoE 8,192 was 2.4% faster, which is noise, since both run the same kernels.

**Real routing changes Qwen3.5's cutoff (measured):** on the ordinary decode groups, Frost leads CuTeDSL by at least 7% on both clocks through T6. The step-1 group behaves differently:
- At T4 its tokens use about 20 distinct experts for 32 routes, against about 30 normally.
- There Frost is 0.96× CuTeDSL at T4 and 0.76× at T8.
- Under the every-group rule, this sets Qwen3.5's cutoff to 3, down from 4.

At T1 routing cannot matter, because one token's top-k experts are distinct. OLMoE and Qwen3 have no recorded routing yet, so their cutoffs above T1 rest on uniform routing.

**Cutoffs** (largest T at which every T up to it passes the 5% test in every group):

| Shape | This run (backend) | All three kernel runs (§2.11) | Backend default (smaller) | Effective with CUDA graphs (sizes 1, 2, 4, 8) |
|---|---|---|---|---|
| olmoe | 2 | 1 | **1** | 1 |
| qwen3 | 4 | 2 | **2** | 2 |
| qwen35 | 3 | 4 | **3** | 2 |

Boundary cells pass in some runs and fail in others, so the default takes the smaller of the two columns. The vLLM commit now uses 1, 2 and 3.

In graph mode a batch of 3 is padded to 4, so Qwen3.5's 3 behaves like 2 there. Eager batches of exactly 3 still use Frost.

**Determinism and accuracy (measured):** every replay was bitwise identical, and every FP32 check passed.

Cost: about 10 minutes of one H100.

### 2.13 End to end through vLLM (e2e1)

**Setup (measured):** one H100 with the pinned vLLM image and both patches, running OLMoE and then Qwen3-30B-A3B. An in-process streaming client follows Srikar's serving protocol: BF16, one GPU, seed 73, a 2,048-token context and batch budget, at most 16 sequences, prefix caching off, and vLLM's production graph mode (`FULL_AND_PIECEWISE`, capture sizes 1, 2, 4, 8, 16, 24 and 32).

- **Arms:** stock (`--moe-backend auto`, which picks CuTeDSL on H100) and `flashinfer_frost` with its default cutoffs, 1 token for OLMoE and 2 for Qwen3.
- **Order:** six deployments per model in Srikar's alternating order. That gives five paired repetitions drawn from three deployments per arm.
- **Cells:** decode at concurrency 1, 2, 4, 8 and 16 (16 requests × 256 tokens); longer prompts at 2 and 8 (8 × 128 tokens); prefill as 8 prompts of 2,000 tokens one at a time, and 8 of 1,024 together.
- **Statistics:** latency ratios are stock over Frost, so above 1 favors Frost. Each is the median over the five pairs, with their range and a 95% bootstrap interval. A new column, *deployment spread*, gives the largest gap between two deployments of the same arm. Because pairs share deployments, it is the noise floor a ratio sits on.
- **Accuracy:** greedy agreement on 32 prompts × 128 tokens. For Qwen3, also GSM8K: the first 250 test problems, non-thinking, at concurrency 2.
- Data: [OLMoE summary](../h100_profiling/results/e2e1/olmoe/summary.md), [Qwen3 summary](../h100_profiling/results/e2e1/qwen3/summary.md), raw files in [`results/e2e1/`](../h100_profiling/results/e2e1/).

**Inter-token latency (measured):** median ITL ratio, stock over Frost, with the range over the five pairs:

| Concurrency | OLMoE (cutoff 1) | Qwen3-30B-A3B (cutoff 2) |
|---|---|---|
| 1 | **1.056** (0.992–1.063): 1.642 → 1.553 ms | **1.070** (1.066–1.072): 4.409 → 4.121 ms |
| 2 | 1.006 (0.993–1.010) | **1.069** (1.068–1.076): 5.649 → 5.284 ms |
| 4 | 1.004 | 1.000 |
| 8 | 1.001 | 1.002 |
| 16 | 1.000 | 0.999 |

- **The gains match the layer-level prediction.** From cold-L2 expert-block times (§2.2), the plan predicted 0.11 ms saved per step for OLMoE and 0.28 ms for Qwen3 at batch 1. The measured savings are 0.089 and 0.288 ms.
- **Above the cutoff, both arms run the same CuTeDSL kernels, and the ratios sit within 0.6% of 1.** These cells act as a placebo, showing the decode measurement is unbiased.
- **Qwen3 is very stable.** Its c=1 pairs span only 1.066–1.072, with a deployment spread of 0.1%. Throughput rises from 217.8 to 232.2 tok/s at c=1 (1.066) and from 334.5 to 354.8 at c=2 (1.064).
- **OLMoE gains in four of five pairs.** Those four are at 1.029 or above, and the fifth is 0.992. Frost's middle deployment ran slower at c=1 (1.596 and 1.633 ms, against 1.539–1.553 ms in the other two). The cause is unverified. A slower tactic is ruled out: e2e2 found tactics move Frost by only about 1%, and the slow deployment did not recur (§2.15).
- Qwen3's longer-prompt cell at c=8 shows 1.043 (range 1.002–1.062), but I don't count it. Its per-repetition values vary by 5–6% within each arm, and the decode cell at the same concurrency shows 1.002.

**Prefill and time to first token (measured):** nothing changes at prefill, which runs CuTeDSL in both arms, and the TTFT ratios are noise.
- OLMoE prefill: 1.047 (2,000 tokens) and 1.041 (8 × 1,024), with a 14% deployment spread. Stock's first deployments were slower, and its later ones caught up.
- Qwen3 prefill: 0.978 and 0.989. For the 2,000-token prompt, per-repetition medians span 46.6–49.1 ms for stock and 46.9–49.4 ms for Frost.
- Four Qwen3 TTFT medians fall below 0.98 (0.885–0.980). Each has a deployment spread of 2–19%, and OLMoE's corresponding cells went the other way.

**CUDA graphs (measured):** checked in every deployment.
- **Capture:** Frost was captured at every size up to the cutoff (size 1 for OLMoE; 1 and 2 for Qwen3), CuTeDSL at the larger sizes, and the stock arm never captured Frost.
- **Eager calls:** no Frost call ran outside a graph, and no eager MoE call was at or below the cutoff.
- **Replay profile:** a profiler window during graph replay shows Frost's FC1 and FC2 kernels launching once per layer per step at c ≤ cutoff (1,488 each for Qwen3: 48 layers × 31 steps). At c=4 the two arms launch identical kernel sets.

**Memory (measured):** identical. The KV cache holds 409,856 tokens (OLMoE) and 149,504 (Qwen3) in both arms, and PyTorch's peak reservation is 13.15 and 57.18 GiB in both. Startup takes 9–12 s longer with Frost: medians of 112 vs 103 s for OLMoE and 122 vs 110 s for Qwen3. Frost's tuning at each size up to the cutoff is the likely cause.

**Accuracy (measured):**
- **Qwen3 GSM8K:** stock 96.0%, Frost 96.8% on 250 problems. 238 were right in both arms, 2 only with stock and 4 only with Frost (exact McNemar p = 0.69). 76 of the 250 outputs are token-identical.
- **Greedy agreement:** outputs diverge, as expected when the decode kernel rounds differently. 15 of 32 OLMoE prompts and 5 of 32 Qwen3 prompts are identical over 128 tokens, and the median first difference is at token 25 and 33 respectively. Before the split, the chosen tokens' log-probabilities differ by a median of 0.0016 nats (OLMoE) and 0.00025 nats (Qwen3).
- **At the split, the top token is usually a near-tie.** The larger of the two arms' top-token probabilities was below 0.5 in all 17 OLMoE splits and in 16 of 27 Qwen3 splits, and at most 0.66 in all but one.
- **The exception is a Qwen3 prompt at token 53.** There Frost inserted a token with probability 0.95 that stock gave at most 0.44 (stock's own pick had 0.56). That is a swing of at least 3 nats on the same token prefix. Earlier in that output, the two arms' chosen-token log-probabilities differed by at most 0.19 nats. num1 traced it to ordinary rounding at a near-tie (§2.14).

**Determinism (measured):**
- **Within a deployment,** both arms reproduce their greedy outputs bitwise at c=1: 21 of 21 repeated pairs for stock and 24 of 24 for Frost, on both models.
- **Across deployments,** Qwen3 is identical in both arms (86 of 86 and 83 of 83 pairs). OLMoE is not, in either arm: 51 of 86 stock pairs and 47 of 83 Frost pairs match.
- Per-deployment tuning looked like the cause, but later runs don't support it. Stock diverged even with pinned tactics (§2.15), and Qwen3.5's Frost stayed identical across different tactics (§2.16). Either way, Frost doesn't make vLLM less reproducible than it is today.

**Harness problems found along the way:**
1. **FlashInfer's autotune cache skips CuTe-DSL compilation (measured).** In the smoke run, the second deployment of each model found the first deployment's entries in FlashInfer's managed autotune cache and skipped tuning. Tuning is also the step that compiles the CuTe-DSL tactics, so they compiled mid-trial instead. FlashInfer logged "CuTeDSL JIT compilation during inference", and a Qwen3 cell at c=16 took 2.0 s instead of 0.5 s. Each deployment now gets an empty autotune directory, and the full run logged no such compilation. A production server restarting with a warm cache would hit the same problem in either arm (inferred). This is worth reporting upstream.
2. **A stale Modal container.** The first full launch went to the smoke run's still-warm container, which was running the code from before the fix. It failed within a minute, while restoring the compile cache. The job now clears that directory first and releases the GPU 2 s after it finishes.
3. **The determinism check was wrong.** As first written, it required every repeated prompt to match across deployments, which stock itself fails on OLMoE. It now requires bitwise reproducibility within a deployment and reports cross-deployment agreement for both arms. This is the only criterion changed after seeing the data.

**Verdict against the pre-set checks:**

| Check | OLMoE | Qwen3 |
|---|---|---|
| Right backend in every deployment; Frost captured exactly up to the cutoff | pass | pass |
| ITL faster at every concurrency up to the cutoff (bootstrap low end above 1) | **fail** (0.992) | pass |
| No median ratio below 0.98 in any cell or metric | pass | **fail** (4 TTFT medians, 0.885–0.980) |
| Bitwise reproducible within a deployment | pass | pass |
| KV cache within 1% of stock | pass | pass |
| GSM8K within noise (McNemar p ≥ 0.05) | not run | pass (0.69) |

Both failures are explained above. OLMoE's comes from one slow Frost deployment. Qwen3's comes from TTFT cells where the kernels are identical and the noise is larger than the gap.

Against the acceptance criteria in §9.2, criterion 3 is met: ITL improves at batch 1–2, and the size is reported with its uncertainty. Criterion 4 is met for Qwen3; OLMoE has no task score.

Cost: about 48 minutes of one H100 for the full run plus 11 for the smoke run, about $4.20 in total.

### 2.14 The Qwen3 divergence traced to rounding (num1)

**Question:** §2.13 left one Qwen3 greedy split unexplained. At output token 53 of prompt `agree-0`, stock picked " greater" (token 7046) at p = 0.561, and Frost picked " all" (678) at p = 0.952. The candidates were the layout patch, a Frost or wrapper bug, and ordinary rounding differences.

**Setup (measured):** one H100 with both patches and e2e1's engine settings. Code: [`frost_integration/numerics/`](../frost_integration/numerics/). Data: [num1 summary](../h100_profiling/results/num1/summary.md).
- **Teacher-forced replay:** e2e1's stock tokens are forced one at a time, without CUDA graphs, so a worker extension can record every layer's MoE inputs and outputs and choose Frost or CuTeDSL per decode step and layer. Its logits are identical to production graph mode, and fresh production runs reproduce e2e1's tokens and log-probabilities exactly.
- **Kernel checks:** all 5,088 recorded one-token MoE calls (steps 1–53, 48 layers, both trajectories) are rerun through stock Frost, Frost called directly, CuTeDSL, Triton and a float64 reference.
- **Control:** production graph mode on e2e1's 32 agreement prompts with stock, Frost and Triton.
- **Bands set before the run:** an outlier has a float64 error above 0.01 and over 3× the larger of CuTeDSL's and Triton's. "Comparable to Triton" means tail rates at most 2× Triton's.

**The patch and the wrapper are bitwise clean (measured):**
- Frost on CuTeDSL's interleaved weights equals stock Frost on a canonical copy in all 5,088 calls at the production tactic, and in all 3,072 comparisons over the 16 FMA tactics at steps 1 and 53.
- Stock Frost, tuned on its own, picks the same tactic, `('ffma', 1, 2)`.
- vLLM's wrapper is bitwise identical to calling Frost directly in all 5,088 calls.

**Frost's error is ordinary (measured):** relative error against float64, per MoE call:

| Kernel | Median | p99 | Max |
|---|---|---|---|
| CuTeDSL | 2.73e-3 | 3.05e-3 | 3.54e-3 |
| Frost | 3.08e-3 | 4.02e-3 | 5.06e-3 |
| Triton | 3.83e-3 | 4.76e-3 | 6.27e-3 |

No call and no expert is an outlier. Per expert, before the top-k outputs are combined, Frost and CuTeDSL have the same error (median 2.31e-3 each). So Frost's small extra error comes from combining the expert outputs (inference).

**The flip is a near-tie (measured):**
- Under CuTeDSL, " greater" beat " all" by a log-odds margin of only 0.25 nats.
- Running Frost in a single layer at token 53 flips the choice for 24 of the 48 layers, 12 of them by an exact tie. Running Frost only at token 53, or only before it, also flips it.
- The two trajectories first differ at decode step 1, layer 0; the prefill is identical. Their MoE inputs differ at rounding scale and fluctuate from step to step (median relative difference 0.01–0.14). They drift up only mildly: about 0.03 averaged over steps 1–10, and 0.05 over steps 40–53.
- Triton also picks " all" at token 53 (p = 0.882).

**Frost diverges about as often as Triton does (measured):**

| Against stock | Prompts diverging | Log-odds changes ≥ 0.5 / ≥ 1 / ≥ 3 nats | Largest swing at a divergence |
|---|---|---|---|
| Frost | 27 of 32 | 7.8% / 1.4% / 0.10% | 3.25 nats (`agree-0`) |
| Triton | 27 of 32 | 11.4% / 1.9% / 0.06% | 2.38 nats |

The rates are per position both arms reached with the same tokens (2,019 and 1,608 positions). Both pairs also show isolated changes above 3 nats away from divergence points, up to 5.6 nats with Frost and 4.4 with Triton.

**Verdict:** the token-53 split is ordinary rounding variation at a near-tie, which any kernel change can trigger. Six of the seven pre-set checks passed. The seventh expected Triton to show a swing of at least 3 nats at a divergence point too; its largest was 2.4.

Cost: about 21 minutes of one H100, about $1.50.

### 2.15 OLMoE with recorded and pinned tactics (e2e2)

**Questions:** is OLMoE's batch-1 gain real, given that one slow Frost deployment pulled e2e1's interval down to 0.992? And how much do FlashInfer's per-deployment tactic choices matter?

**Setup (measured):** the e2e1 harness (§2.13) on OLMoE. It now also records each deployment's autotuned tactics (CuTeDSL per token bucket, Frost per batch size); GPU clocks, temperature, power and clock-limit reasons per trial; and any kernel compiled after warmup. A CuTeDSL compile after warmup fails the deployment. Two phases:
- **Autotuned:** 12 alternating deployments, 6 per arm, giving 11 pairs.
- **Pinned:** 6 deployments (5 pairs) serving a pinned store, which holds, for each operation, the tactic most autotuned deployments chose. Every lookup hits it, so nothing is tuned, and the harness runs every token bucket once before graph capture (see below).

Data: [autotuned summary](../h100_profiling/results/e2e2/tuned/summary.md), [pinned summary](../h100_profiling/results/e2e2/pinned/summary.md), raw files in [`results/e2e2/`](../h100_profiling/results/e2e2/).

**Batch-1 decode (measured):**

| Run | ITL ratio at c=1 | Range over pairs | 95% CI | Pairs |
|---|---|---|---|---|
| e2e1 (§2.13) | 1.056 | 0.992–1.063 | 0.992–1.063 | 5 |
| e2e2, autotuned | **1.059** | 1.048–1.064 | 1.057–1.060 | 11 |
| e2e2, pinned | **1.065** | 1.063–1.077 | 1.063–1.077 | 5 |

- Every pair favors Frost in both phases. Above the cutoff, the decode and longer-prompt ITL ratios are 0.998–1.002 autotuned and 0.994–1.004 pinned.
- e2e1's slow Frost deployment (1.60–1.63 ms) did not recur. Frost's batch-1 ITL stayed within 1.51–1.55 ms in every deployment.
- SM clocks held a median of 1,980 MHz in every deployment. Two pinned Frost deployments dipped briefly to 1,920 and 1,965 MHz under the software power cap.
- Every time-to-first-token median favored Frost in the autotuned phase (1.01–1.17), and 8 of 9 did in the pinned phase. Deployment spreads were 10–50%. Prefill runs the same kernels in both arms, Qwen3's ratios went both ways in e2e1, and Qwen3.5's sit at 0.98–1.02 (§2.16). But OLMoE's have now favored Frost in nearly every cell of three runs, which is unexplained.

**The autotuner is unstable (measured):**
- No CuTeDSL token bucket got the same tactic in all 12 deployments. The most common choice for a bucket won between 3 and 11 of the 12.
- Across the six recorded Frost deployments, the batch-1 tactic split two-two-two over `('ffma', 1, 1)`, `('ffma', 1, 2)` and `('ffma', 2, 1)`.
- The tactic moves Frost by about 1%. With each trial assigned the tactic its container actually ran, batch-1 ITL averaged 1.517 ms with `(1, 2)`, 1.522 with `(1, 1)` and 1.539 with `(2, 1)`. That is far too little to explain e2e1's slow deployment, whose cause remains unknown.

**Determinism (measured):**
- **Within one process,** both arms reproduce bitwise in both phases. The autotuned summary reports Frost at 57 of 59, because two "same-deployment" pairs span the preemption's two containers; within a process it is 47 of 47.
- **Autotuned, across deployments:** stock matched 541 of 541 pairs despite 12 different CuTeDSL tactic sets. Frost matched 80% of pairs between deployments that shared its batch-1 tactic, and 63% of the rest. Qwen3.5's Frost later stayed bitwise identical across deployments whose batch-1 tactics all differed (§2.16), so the tactic may not be the cause.
- **Pinned, across deployments:** Frost matched 83 of 83. Stock, with identical tactics everywhere, diverged on 26 of 86 pairs. That is unexplained, and it contradicts e2e1's guess that tuning caused stock's divergence.
- Greedy agreement between the arms was 16 of 32 prompts in both phases (15 in e2e1).

**Mid-inference compiles: root cause and fix (read in source; measured):** vLLM's FlashInfer warmup runs a single forward at 2,048 tokens. On an autotune-cache hit, FlashInfer compiles only the tactic that forward runs. So the CuTeDSL tactics for the eager prefill buckets (64–1,792 tokens) compile on first use, during inference. Running a dummy forward per bucket before graph capture fixes it: the pinned phase did, and compiled nothing during inference. This is a candidate upstream fix for vLLM's warmup.

**Preemption (measured):** Modal preempted the first container mid-run. The restart reran deployments 0–2 and skipped trials that already existed. [`preemption.json`](../h100_profiling/results/e2e2/preemption.json) lists the 46 trials from the first container. All 11 batch-1 pairs stayed within one container. Rep 2 of every other cell paired the two containers; without those pairs, the cells above the cutoff stay at 0.998–1.003. The pinned phase ran entirely after the restart.

**Pre-set checks:**
- **Autotuned:** within-deployment reproducibility failed, from the preemption artifact above.
- **Pinned:** "no median below 0.98" failed, on longer-prompt throughput and latency at c=8 (0.976, 0.975) and time to first token at c=2 (0.950). All are above the cutoff, where both arms run the same kernels.
- Every other check passed.

Cost: about $3.90 of H100 time, including a smoke run.

### 2.16 Qwen3.5 end to end (e2e3, e2e4)

**Setup (measured):** Qwen3.5-35B-A3B, text only, staged and checksum-verified on CPU (24 files, 71.9 GB), in the e2e2 harness at 0.945 of GPU memory with cutoff 3. Cells: decode at concurrency 1, 2, 4 and 8, longer prompts at 2 and 8, and both prefill cells.
- **e2e3** was a first attempt that stopped after the stock deployment (below).
- **e2e4** is the comparison: six alternating deployments and five pairs, under a 40-minute wall budget.

Data: [e2e3 summary](../h100_profiling/results/e2e3/qwen35/summary.md), [e2e4 summary](../h100_profiling/results/e2e4/qwen35/summary.md).

**It fits (measured):** every deployment used 76,703 of 81,559 MiB (nvidia-smi), kept 487,424 KV-cache tokens and captured CUDA graphs in production mode, with all 40 MoE layers on the arm's experts class.

**Decode (measured, e2e4):**

| Concurrency | ITL, stock → Frost (ms) | Ratio | Range over pairs |
|---|---|---|---|
| 1 | 3.737 → 3.501 | **1.066** | 1.060–1.076 |
| 2 | 4.475 → 4.138 | **1.076** | 1.062–1.086 |
| 4 | 5.945 → 5.946 | 1.000 | 0.997–1.000 |
| 8 | 8.401 → 8.414 | 0.999 | 0.997–1.000 |

- Throughput rises 1.060× at c=1 and 1.065× at c=2, and the longer-prompt cell at c=2 gains 1.074× in ITL.
- The saving is 0.236 ms per token at c=1 and 0.337 ms at c=2. cutoffs1's layer times predicted 0.21 and 0.31 ms (5.25 and 7.72 µs per layer, × 40 layers).
- Frost was captured only at sizes 1 and 2. Graph padding sends a batch of 3 to size 4, on CuTeDSL, so the cutoff of 3 acts as 2 (§7.4). Frost never ran outside a graph.
- Prefill is unchanged: 1.001 for 2,000 tokens and 1.018 for 8 × 1,024, with deployment spreads of 7% and 20%. Every time-to-first-token median sits at 0.98–1.02, unlike OLMoE's (§2.15).
- Frost's batch-1 tactic differed in all three Frost deployments, and its batch-1 ITL stayed within 3.47–3.52 ms. In one deployment, FlashInfer's store recorded Frost's batch-3 tactic as -1, the untuned default; batch 3 never runs in graph mode.
- SM clocks held 1,980 MHz throughout, and there was no preemption.

**Memory, accuracy and determinism (measured, e2e4):**
- The KV cache (487,424 tokens) and PyTorch's peak reservation (64.89 GiB) are identical in both arms. Median startup is 146 s for stock and 151 s for Frost.
- Greedy outputs are identical on 14 of 32 prompts over 128 tokens, with the median first difference at token 49.5. All 18 splits are near-ties: the larger top-token probability was at most 0.57. There is no task score for Qwen3.5.
- Both arms are bitwise reproducible within and across deployments: stock 21/21 and 86/86, Frost 24/24 and 83/83, rechecks 16/16 each. Frost's held even though each of its deployments tuned a different batch-1 tactic.

**A compile outside the MoE path (measured):**
- vLLM compiles a gated delta-rule Triton kernel (`_fused_gdn_gated_rms_norm_kernel`, in the linear-attention layers) the first time a deployment runs c=8.
- In e2e3, the compile gate treated that as fatal and stopped the run after the stock deployment. The gate now fails only on CuTeDSL compiles.
- In e2e4, the narrowed gate recorded it once per deployment without failing. Every c=8 pair contains at least one affected trial; using only unaffected trials, c=8 is 0.999.

**Pre-set checks (e2e4):** all passed.

**Preemption (e2e3 only):** Modal preempted e2e3's first container during engine startup, after a 711 s compile-cache restore.

Cost: e2e4 about 28 minutes of one H100, about $2.00; e2e3 about $1.54.

---

## 3. How vLLM picks and runs an MoE backend (at the pin)

### 3.1 Call path

1. The model's MoE layer owns an `UnquantizedFusedMoEMethod` (in `vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py`).
2. At construction, `select_unquantized_moe_backend()` (in `vllm/model_executor/layers/fused_moe/oracle/unquantized.py`) picks a backend:
   - If the user passed `--moe-backend X`, `map_unquantized_backend` maps the string to an `UnquantizedMoeBackend` enum value, and `oracle.return_or_raise` checks that its experts class supports this config.
   - Otherwise it walks `_get_priority_backends()`. On SM90 that list starts with `FLASHINFER_CUTEDSL`, which is why CuTeDSL is the H100 default.
   - `backend_to_kernel_cls(backend)` returns the experts class(es) to try.
3. After the weights load, `process_weights_after_loading` → `_setup_kernel`:
   - `convert_to_unquantized_kernel_format(backend, ...)` rewrites `w13` and `w2` into the kernel's layout **once**, and `replace_parameter` stores them back on the layer.
   - `make_unquantized_moe_kernel(...)` builds a `FusedMoEKernel`, which combines "prepare/finalize" (communication; a passthrough on one GPU) with an instance of the experts class.
   - `fused_experts.process_weights_after_loading(layer)` gives the experts class a hook for per-layer setup.
4. On every forward pass, `UnquantizedFusedMoEMethod.apply` → `moe_kernel.apply(...)` → your experts class's `apply(output, hidden_states, w1, w2, topk_weights, topk_ids, activation, ...)`. Here `w1` and `w2` are the layer's current converted parameters.

### 3.2 When each piece of code runs

| Stage | How often | What happens | What it means for this backend |
|---|---|---|---|
| Model load | Once | Backend chosen; weights converted | CuTeDSL's own branch builds its interleave, which Frost reads in place; Frost compiles here (§7.5) |
| Profiling / dummy runs | A few times | Eager forward passes with fake data | First calls to `apply`; safe place for lazy setup |
| FlashInfer autotune (`kernel_warmup.py`) | **One dummy forward at `max_num_batched_tokens`** inside `fi_utils.autotune(...)` | FlashInfer ops tune their buckets | Frost never sees this T, so the backend tunes every Frost size inside this pass ([§7.5](#75-compilation-and-autotuning)) |
| CUDA graph capture | Once per capture size | `apply` runs once per size and its launches are recorded | The `T ≤ cutoff` branch is decided here |
| Serving | Every step | The graph replays and Python does not run | The branch costs nothing at runtime |

**The key implication:** a choice based on `hidden_states.shape[0]` is free, because every batch size gets its own graph. A choice based on *which experts were picked* (overlap) is impossible this way, since only the GPU knows that at replay time.

### 3.3 Modular vs monolithic experts

- **Modular** (`mk.FusedMoEExpertsModular`): receives top-k ids and weights and writes into `output`. CuTeDSL and CUTLASS use it, and so does this backend.
- **Monolithic** (`mk.FusedMoEExpertsMonolithic`): receives router logits. If `supports_precomputed_routing()` is true, `apply_precomputed_routing(...)` takes top-k ids and weights and **returns a tensor**. vLLM's TRT-LLM BF16 backend (`experts/trtllm_bf16_moe.py`) is the example. The backend doesn't need it: with the FlashInfer patch, Frost writes the modular `output` buffer in place.

### 3.4 Facts about the pin

- `requirements/cuda.txt` pins `flashinfer-python==0.7.6.post1`.
- The backend strings live in `InTreeMoEBackend` in `vllm/config/kernel.py`; `validate_moe_backend` rejects unknown names.
- vLLM at the pin contains **no** reference to Frost, Colonels or FlashInfer's `MoELayer`. The backend is the first use of FlashInfer's unified MoE API in vLLM.
- `vllm/utils/flashinfer.py` provides `is_flashinfer_autotuning()`, which returns `AutoTuner.get().is_tuning_mode`. That is the hook the backend uses to tune Frost.

---

## 4. Frost's API in FlashInfer 0.7.6.post1

All read in source unless marked otherwise.

**Configuration**
- `FrostLowLatencyConfig(max_num_tokens=2)`. It accepts 1–8, and the docstring says to set it up to 8 for tuning. It is explicitly opt-in: FlashInfer leaves it out of its default backend list.
- The docstring adds: *"Prepare other backend views as well to permit fallback for larger inputs."* That supports the design in this report.

**Weights**
- `FrostLowLatencyConfig.prepare_bf16_weights(w1, w2, activation=SwiGLU())` takes `w1 = [E, 2I, H]` in **`[up; gate]` order** and `w2 = [E, H, I]`.
- It returns `{"w1_weight": [E, 2P, H], "w2_weight": [E, H, P]}`, where `P = ceil(I/128)·128`. When `I % 128 == 0`, `P == I` and the result is the input made contiguous.
- Requirements: `H % 128 == 0`, `I % 32 == 0`, CUDA tensors of matching dtype.
- Our patch adds `gated_weight_group_size` to these helpers and to weight views, so Frost can read grouped `[up G | gate G]` rows (§5).

**Which batches it accepts**
- `_accepts_shape` requires a 2-D input, `1 ≤ T ≤ max_num_tokens`, `H ≥ 128` and `H % 128 == 0`.
- BF16 runs on FMA tactics with top-k ≤ 32. On SM90, BF16 uses FMA only for our shapes. The tensor-core path is limited to specific geometries none of our models use.

**Calling it.** Frost has no plain functional entry point. You go through `MoELayer`:

```python
from flashinfer.fused_moe import (
    BackendOptions, ExpertConfig, FrostLowLatencyConfig, MoEActivationPack,
    MoEConfig, MoELayer, MoEWeightPack, QuantConfig, RoutingConfig, SwiGLU,
)

layer = MoELayer(MoEConfig(
    routing=RoutingConfig(num_experts=E, top_k=k),
    quant=QuantConfig(),                       # BF16 in, BF16 weights, BF16 out
    experts=ExpertConfig(intermediate_size=I, local_num_experts=E,
                         local_expert_offset=0, num_fused_shared_experts=0),
    activation=SwiGLU(),
    backend=BackendOptions(candidates=(FrostLowLatencyConfig(max_num_tokens=8),)),
))
pack = MoEWeightPack()
pack.prepare_for("frost_low_latency", {"w1_weight": w13_up_gate, "w2_weight": w2})
y = layer(MoEActivationPack(x_bf16, None, topk_ids_int32, topk_weights_fp32), pack)
```

This is exactly what our profiling harness does (`frost_arm` in [`h100_profiling/arms.py`](../h100_profiling/arms.py)), and it captured and replayed in CUDA graphs throughout run2. (measured)

**Weight packs**
- `MoEWeightPack.prepare_for(key, view)` just stores the dict; it doesn't copy. `get_view(key)` returns it.
- Frost has no alias keys. It looks only for `"frost_low_latency"`, and checks that each tensor has exactly the expected shape, BF16 dtype, contiguity and 16-byte alignment.

**Activation packs**
- `MoEActivationPack(hidden_states_q, hidden_states_scale, topk_ids, topk_weights)`. The default routing mode is `PackedPrecomputed`.
- `topk_ids` must be `int32`; `topk_weights` must be `float32`.
- The pack has an `output=` field, but in stock 0.7.6.post1 **only Prims-TS writes into it. Frost allocates its own output**, which is why the copy in §2.8 was needed. Our patch makes finalized BF16/FP16 Frost write it in place.

**Winner selection in `MoELayer.__call__`**
- Each call computes the eligible runners: those that support the routing mode and `accepts()` this batch.
- Winners are cached per `(bucket, mode, eligible)`. If any eligible runner is Frost, the bucket is the **exact T**.
- If only one runner is eligible, it calls `AutoTuner.choose_one` for the tactic and does no cross-backend timing.
- If **more than one** runner is eligible, it **times them with `bench_gpu_time(use_cuda_graph=True)`** on the first call for that bucket. That must not happen during vLLM's graph capture. It is the main hazard of dispatching inside `MoELayer` (§6), and why the backend gives its `MoELayer` only one candidate.

**Other limits**
- `ExecutionConfig.tune_max_num_tokens` defaults to 8192, and `MoELayer` raises if T exceeds it. That would only matter if prefill-sized batches went through `MoELayer`.
- In stock 0.7.6.post1 the output is a fresh `[T, H]` BF16 tensor per call. Workspaces are allocated with `torch.empty` per call, which is fine under graph capture.

**Tactics vary by T and card** (measured, run2 autotune winners):

| Shape | T1 | T2 | T4 | T8 |
|---|---|---|---|---|
| olmoe | `('ffma',1,1)` | `('ffma',1,1)` | `('ffma',4,1)` / `('ffma',1,1)` | `('ffma',4,1)` |
| qwen3 | `('ffma',1,2)` | `('ffma',2,2)` / `('ffma',2,1)` | `('ffma',8,1)` | `('ffma',4,1)` |
| qwen35 | `('ffma',1,2)` | `('ffma',1,1)` | `('ffma',4,1)` | `('ffma',4,1)` |
| mixtral | `('ffma',1,1)` | `('ffma',1,2)` | `('ffma',1,8)` | `('ffma',1,4)` |
| dsv3 | `('ffma',1,1)` | `('ffma',1,1)` | `('ffma',1,1)` | `('ffma',1,1)` |

Without tuning, `forward(tactic=-1)` falls back to `("ffma", 1)` (read in source). That is correct but not tuned for most cells.

---

## 5. Weight layouts and memory

| Consumer | `w13` layout (`[E, 2I, H]`) |
|---|---|
| vLLM checkpoint, Triton | `[gate; up]` halves |
| vLLM `FLASHINFER_CUTLASS` (design A) | `swap_w13_to_w31(w13)`: `[up; gate]` halves, contiguous |
| FlashInfer Frost, stock | `[up; gate]` halves, I padded to a multiple of 128 |
| vLLM `FLASHINFER_CUTEDSL` on Hopper, and `flashinfer_frost` | `[up 0:32 \| gate 0:32 \| up 32:64 \| …]` (`interleave_w13_up_gate_for_flashinfer_cutedsl_sm90`), I rounded up to a multiple of 32 |
| FlashInfer Frost with our patch | `[up G \| gate G \| …]` for any G that is a multiple of 8 dividing the padded I; vLLM passes G = 32 |

`w2` is `[E, H, I]` for all of them. (read in source)

**How the sharing works (read in source):**
- **FlashInfer side (§2.10):** with `gated_weight_group_size` G, Frost's FC1 reads up row r at physical row r + G·⌊r/G⌋, and its gate row G rows later instead of I rows later. Bytes, coalescing and FMA tactics are unchanged, and tensor-core tactics are excluded. FlashInfer raises unless G is a positive multiple of 8 that divides the padded I.
- **vLLM side:** the oracle converts `flashinfer_frost` weights with CuTeDSL's own branch, and a test asserts the results are equal. Each Frost call registers the layer's `w13` and `w2` with G = 32.
- **The one constraint:** Frost pads I to a multiple of 128 and CuTeDSL doesn't, so the backend requires I % 128 == 0. OLMoE (1,024), Qwen3-30B-A3B (768) and Qwen3.5-35B-A3B (512) qualify; a tensor-parallel split such as 768 / 4 = 192 would not.

**Memory (measured):** registering CuTeDSL's tensors with Frost allocated 0 bytes, and they are pointer-equal to the layer's (§2.10). End to end, both arms had identical KV-cache capacity and peak reserved memory (§2.13).

---

## 6. Design options considered

| | A. Frost + CUTLASS | B. Frost + CuTeDSL, two copies | **C. Frost + CuTeDSL, one shared copy** |
|---|---|---|---|
| Large-batch path | vLLM's CUTLASS experts | CuTeDSL (today's default) | CuTeDSL (today's default) |
| Weight copies | One: CUTLASS already uses Frost's `[up; gate]` layout | Two | One: Frost reads CuTeDSL's interleave through the FlashInfer patch |
| Prefill compared with today | 5–29% slower expert time at 1,024–8,192 tokens (measured, §2.9) | Unchanged | Unchanged (measured, §2.12, §2.13) |
| Determinism | Frost yes; CUTLASS **no** at T ≥ 2 (measured, §2.9) | Yes | Yes (measured) |
| Dependency change | None | None | The FlashInfer patch (§2.10) |
| Outcome | Built (`phasemoe/frost-349acd6`), dropped after run3 | Rejected: doesn't fit Qwen3-30B-A3B | **Built and measured** |

**Also considered:**
- **Dispatching inside FlashInfer's `MoELayer`**, with Frost and a large-batch kernel as candidates. FlashInfer would pick per T by timing. But it cross-times candidates with CUDA graphs on the first call at each T, which must not happen during vLLM's capture, and prefill-sized batches would need `tune_max_num_tokens` ≥ `max_num_batched_tokens` (read in source, §4). Dispatching in vLLM by token count is simpler and free at replay (§3.2).
- **Colonels instead of Frost.** It matches Frost at 1–2 tokens, but it is nondeterministic and needs a pre-release FlashInfer (§2.4). Revisit after a stable 0.7.8 ships.

Option C changes only small batches. Above the cutoff, the backend calls `FlashInferCuteDSLSm90Experts.apply` unchanged, so everything else is today's tested default.

---

## 7. Implementation as built

All read in source in the two patches unless marked otherwise.

### 7.1 Files

**vLLM**, against the pin ([`vllm-flashinfer-frost.patch`](../frost_integration/vllm-flashinfer-frost.patch)):

| File | Change |
|---|---|
| `vllm/model_executor/layers/fused_moe/experts/flashinfer_frost_moe.py` (new) | `frost_max_tokens`, `FrostDecodePath` and `FlashInferFrostExperts` |
| `vllm/model_executor/layers/fused_moe/oracle/unquantized.py` | Enum `FLASHINFER_FROST`, its string mapping and `backend_to_kernel_cls` branch; shares CuTeDSL's weight conversion and its round-up of I to 32; added to no priority list |
| `vllm/config/kernel.py` | `"flashinfer_frost"` in `InTreeMoEBackend` and in the `moe_backend` docs |
| `vllm/envs.py` | `VLLM_FLASHINFER_FROST_MAX_TOKENS` |
| `vllm/utils/flashinfer.py` | `has_flashinfer_frost_moe()` |
| `docs/design/moe_kernel_features.md` | A row for the new experts class |
| `tests/kernels/moe/test_flashinfer_frost_moe.py` (new) | Kernel tests (§7.8) |
| `tests/kernels/moe/test_unquantized_backend_selection.py` | Selection, cutoff-policy and shared-layout tests |

**FlashInfer**, against 0.7.6.post1 ([`flashinfer-frost-gated-weight-group.patch`](../frost_integration/flashinfer-frost-gated-weight-group.patch)):
- `api.py` adds the argument and docs, and Frost's `prepare.py` adds validation and a grouped layout.
- `runner.py` adds view validation, tactic filtering, the autotuner key and the caller's output.
- `fma/bf16/fma_fc1.py` and `runtime.py` carry the row mapping, and there is a new test file.

Both changes are Python; Frost's kernels are CuTe DSL, compiled at run time, so neither project needs a build. The vLLM change is a 388-line experts module, 545 lines of tests and small edits to five files. The FlashInfer change is about 160 lines of source and 200 of tests.

### 7.2 Selection

- `--moe-backend flashinfer_frost` maps to `UnquantizedMoeBackend.FLASHINFER_FROST`, whose experts class is `FlashInferFrostExperts`. It is in no priority list, so `auto` still picks CuTeDSL on H100 (a selection test checks this).
- `FlashInferFrostExperts.is_supported_config` is CuTeDSL's check plus `FrostDecodePath.unsupported_reason`. A supported layer has BF16 activations, gated SiLU without a clamp limit, no expert biases, H and I divisible by 128, top-k ≤ 32, and one rank holding every expert (TP, EP and DP all 1).
- The device check adds SM90 and `has_flashinfer_frost_moe()`. That helper requires FlashInfer's MoE and CuTe DSL modules, the unified `MoELayer` API, and `gated_weight_group_size` in the signature of `FrostLowLatencyConfig.prepare_bf16_weights`. **So on unpatched FlashInfer the backend cannot be selected.**
- Explicitly requesting the backend for an unsupported layer raises with the reason, as for any explicit backend. Selection tests cover FP16, I = 96, TP = 2 and FlashInfer without the patch.

### 7.3 Dispatch

`FlashInferFrostExperts` subclasses `FlashInferCuteDSLSm90Experts` and overrides `process_weights_after_loading` and `apply`, plus the support checks above. Its `apply` does three things:
1. If FlashInfer autotuning is active, it tunes Frost first (§7.5).
2. If 0 < T ≤ cutoff, it runs Frost and returns. The exception is a CUDA graph captured before Frost was compiled: then it logs a warning once and lets CuTeDSL serve that captured size.
3. Otherwise it calls `FlashInferCuteDSLSm90Experts.apply` unchanged.

`FrostDecodePath` holds everything Frost-specific, so CuTeDSL's experts could own it directly if Frost became an option of that backend. Its `run` method:
- Builds the `MoEWeightPack` on every call from the `w1` and `w2` arguments, with `gated_weight_group_size=32`, so a weight reload can't leave stale pointers. Graph-replayed decode doesn't run Python, so this costs nothing there.
- Casts `topk_ids` to int32 and `topk_weights` to float32, as Frost requires.
- Passes vLLM's `output` buffer as `MoEActivationPack.output` when it is contiguous and 16-byte aligned, so Frost writes it in place. Otherwise it copies Frost's result. An input that isn't contiguous and 16-byte aligned is cloned first.
- Passes unit weights when `apply_router_weight_on_input` is set, since the router weights are then already applied to the input (top-1 models such as Llama 4).
- Uses one lazily built `MoELayer` per vLLM layer, with `FrostLowLatencyConfig(max_num_tokens=8)` as its only candidate, so FlashInfer never cross-times backends.

### 7.4 Cutoff policy

```python
def frost_max_tokens(moe_config: FusedMoEConfig) -> int:
    override = envs.VLLM_FLASHINFER_FROST_MAX_TOKENS
    if override is not None:
        return max(0, min(override, FROST_TOKEN_LIMIT))  # FROST_TOKEN_LIMIT = 8
    if moe_config.intermediate_size_per_partition <= 1024:
        if moe_config.num_experts >= 256:
            return 3  # Qwen3.5-35B-A3B
        if moe_config.num_experts >= 128:
            return 2  # Qwen3-30B-A3B
        if moe_config.num_experts >= 64:
            return 1  # OLMoE-1B-7B
    return 0
```

The model-name comments are added here. Each value is the smaller of the backend's own cutoff and the cutoff from all three kernel runs (§2.12). Larger or fewer experts, such as DeepSeek-V3's (I = 2,048) or Mixtral's (8 experts), get 0 and run CuTeDSL throughout. Setting the variable to 0 does the same for any model, which is useful for A/B tests. The backend logs the chosen value once per model.

**Why the cutoff depends on the expert shape (interpretation):** Frost reads an expert's weights once per route, so it loses ground as tokens start sharing experts. That happens sooner with fewer or larger experts, and sooner when decode tokens agree on their experts. Recorded Qwen3.5 decode routing lowered its cutoff from 4 to 3 (§2.12). For OLMoE and Qwen3, every size above 1 token was judged on uniform routing only. At 1 token routing cannot matter, because one token's experts are always distinct.

**Interaction with CUDA-graph padding:** vLLM pads graph-replayed decode batches up to a capture size, and the cutoff compares against the padded T. Our end-to-end runs captured sizes 1, 2, 4, 8, 16, 24 and 32. So in graph mode, Qwen3.5's cutoff of 3 behaves like 2: a batch of 3 runs as 4, on CuTeDSL. e2e4's graph counters confirm that Frost was captured only at sizes 1 and 2 (§2.16). Eager batches of exactly 3 still use Frost. Padded rows run real routes, which is harmless.

### 7.5 Compilation and autotuning

**The problem:**
- Frost compiles its kernels for each batch size on first use, and tunes its tactic per exact T. The best tactic changes with T (measured, §2.9).
- vLLM's FlashInfer warmup runs one dummy forward at `max_num_batched_tokens` inside `fi_utils.autotune(...)`. CuTeDSL serves that batch, so Frost would never be tuned.
- Frost cannot compile while a CUDA graph is being captured.

**What the backend does:**
- **At weight load,** `process_weights_after_loading` calls `FrostDecodePath.warm`, which runs Frost once at every batch size from 1 to the cutoff. This compiles Frost before any graph capture, even with autotuning disabled, and surfaces FlashInfer support errors at load time.
- **During FlashInfer's autotune pass,** `apply` calls `FrostDecodePath.tune` before CuTeDSL runs the dummy batch. It first resets the `MoELayer`'s cached winner, because a winner cached by an earlier untuned call would survive tuning. Then it runs every batch size from 1 to the cutoff inside the tuning context.
- Both use synthetic routing in which each token goes to distinct experts, spread across the batch as in decode traffic, because dummy-run routes can collapse onto a few experts.

**Verified (measured):** the kernel tests check that the autotuning forward runs every Frost size, and that a graph captured right after loading replays Frost (hybrid1). End to end, every Frost layer was warm and captured at every size up to the cutoff, in every deployment (e2e1). e2e2 found one Frost entry per batch size in FlashInfer's store, and deployments serving a pinned copy of the store left it unchanged. Which tactic wins varies from one deployment to the next (§2.15). Frost adds 9–12 s to startup (§12).

### 7.6 What runs at each batch size

- **Decode at T ≤ cutoff:** Frost, captured in the CUDA graph for that size, writing vLLM's output buffer in place.
- **Every larger batch, including prefill:** CuTeDSL, exactly as with `--moe-backend auto`. It is captured at the capture sizes, and runs outside graphs above the largest one (32 tokens in our runs).

End to end, call counters and a replay profile confirmed this in every deployment (measured, §2.13).

### 7.7 Support matrix

| Dimension | Supported | Otherwise |
|---|---|---|
| GPU | SM90; tested on H100 only | Not selectable |
| FlashInfer | With the `gated_weight_group_size` patch | Not selectable |
| dtype | BF16 activations and weights | Rejected (the FlashInfer patch also covers FP16 views, but the vLLM backend accepts BF16 only) |
| Activation | Gated SiLU without a clamp limit | Rejected |
| Bias | None | Rejected |
| Geometry | H % 128 == 0, I % 128 == 0, top-k ≤ 32 | Rejected |
| Parallelism | One rank with every expert (TP, EP and DP all 1) | Rejected |
| Expert shape without a measured cutoff | Cutoff 0: CuTeDSL throughout | Set `VLLM_FLASHINFER_FROST_MAX_TOKENS` |

### 7.8 Tests

- **vLLM kernel tests** (`test_flashinfer_frost_moe.py`, skipped unless the device is SM90 with patched FlashInfer): 1 to 64 tokens on a small shape and the three model geometries, against an FP32 reference. They also check the dispatch boundary and its override, weight and output sharing, agreement with CuTeDSL, tuning of every Frost size, graph capture with and without warm-up, determinism, and router weights applied on the input.
- **vLLM selection tests:** explicit selection and its rejections, `auto` staying on CuTeDSL, the cutoff policy, and identical weight conversion.
- **FlashInfer tests:** bitwise equality with canonical rows for every tactic, sharing without a copy, tensor-core exclusion, view validation and in-place output.

---

## 8. Pitfalls checklist

1. **Layout mismatch:** reading the interleave as halves gives plausible-looking but wrong outputs. The shared-layout and Frost-versus-CuTeDSL tests catch it.
2. **I not divisible by 128:** Frost pads I to 128 and CuTeDSL doesn't, so the shapes would differ, for example after a tensor-parallel split (768 / 4 = 192). The support check rejects these.
3. **dtypes:** `topk_ids` must be int32 and `topk_weights` float32. The backend casts them; the casts are captured in the graph and are tiny.
4. **Untuned or uncompiled Frost:** without §7.5, Frost would run its untuned default tactic, or fail to compile during capture. A size captured before Frost compiled falls back to CuTeDSL with only a warning, a silent performance loss.
5. **Cross-backend timing during capture:** keep Frost the only candidate in its `MoELayer` (§4).
6. **FlashInfer's managed autotune cache (measured, §2.13; root cause §2.15):** on a cache hit, FlashInfer compiles only the tactic that vLLM's single 2,048-token warmup forward runs. The eager prefill buckets then compile mid-inference. Either give each deployment an empty `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`, or run a dummy forward per bucket before capture. A production restart would be affected in either arm (inferred).
7. **An unstable autotuner (measured, §2.15, §2.16):** repeated deployments pick different tactics for every CuTeDSL bucket and for Frost's batch 1, which moves Frost's speed by about 1%. On OLMoE, Frost's greedy outputs agreed less often across deployments with different tactics, but on Qwen3.5 they were identical anyway. Pinned tactics gave reproducible Frost outputs on OLMoE, though not stock's.
8. **Graph padding:** a cutoff of 3 acts like 2 in graph mode (§7.4).
9. **Defaults:** don't add the backend to any priority list; it is opt-in.
10. **FlashInfer version:** the backend needs the patch on top of the pinned 0.7.6.post1; test on exactly that. Run2 used 0.7.8rc3.
11. **End-to-end noise:** time to first token varied by up to 50% between deployments of the same arm (§2.13, §2.15). Judge prefill against that spread and against the placebo cells.
12. **Compile gates scoped to the MoE path:** Qwen3.5's linear-attention layers compile a Triton kernel the first time a deployment runs c=8. A gate on every kernel stopped e2e3 for a reason unrelated to the backend; the MoE-only gate let e2e4 run and recorded the affected trials (§2.16).
13. **Modal containers:**
    - After a redeploy, a warm container can still take the next call with the old code. The end-to-end job clears its cache and exits 2 s after finishing.
    - Preemption restarts an input in a new container, so a deployment name or a pair can span two processes (§2.15). The job now keeps finished steps and reruns a partial step in full.
    - A compile-cache restore once took 711 s of GPU time, against 5–74 s in other runs (§2.16).
14. **Commit hygiene:** no co-author or tool trailers in commits (project rule).

---

## 9. Validation

### 9.1 What was run

| Stage | Run | Result | Details |
|---|---|---|---|
| FlashInfer patch | feas1 | FlashInfer tests 45 of 45; 2,016 of 2,016 forced-tactic outputs bitwise identical to stock Frost; 0 bytes allocated; latency within ±2% of stock Frost in 19 of 21 cells | §2.10 |
| vLLM backend | hybrid1 | Backend tests 45 of 45, selection 70 of 70, CuTeDSL 35 of 35; with the tactic pinned, any layout cost is below about 1% | §2.11 |
| Cutoffs through the backend | cutoffs1 | No overhead over the raw kernel; matches CuTeDSL from 16 to 8,192 tokens; cutoffs 1, 2 and 3 | §2.12 |
| End to end | e2e0 (smoke), e2e1 | Decode gains at batches 1–2 as in §0; prefill, memory and accuracy unchanged | §2.13 |
| Numerics of the one large divergence | num1 | Ordinary rounding at a near-tie; patch and wrapper bitwise clean on 5,088 calls; Frost's float64 error between CuTeDSL's and Triton's | §2.14 |
| OLMoE with recorded and pinned tactics | e2e2 | 1.059× autotuned (11 pairs) and 1.065× pinned at batch 1; the autotuner is unstable; root cause of mid-inference compiles | §2.15 |
| Qwen3.5 | e2e3, e2e4 | Fits on one H100; 1.066× and 1.076× at batches 1 and 2; prefill and memory unchanged; bitwise reproducible across deployments | §2.16 |

The layer-level runs used Srikar's protocol (§2.1). The end-to-end runs used his serving protocol, with alternating deployments and paired repetitions.

### 9.2 Acceptance criteria

| Criterion, set before the GPU runs | Status |
|---|---|
| 1. The backend's tests pass on an H100 | **Met** (hybrid1) |
| 2. At the layer level, faster than CuTeDSL at T ≤ cutoff on OLMoE and Qwen3 shapes, and no more than about 2% slower above it at decode sizes | **Met.** The cutoffs are where Frost passes the 5% test. Above them the backend runs CuTeDSL: 0.999–1.003 of it from 16 to 8,192 tokens (cutoffs1), and decode ITL ratios of 0.994–1.006 end to end (e2e1, e2e2, e2e4) |
| 3. End to end, inter-token latency improves at batches 1–2, reported with uncertainty, and time to first token is reported | **Met** on all three models. Qwen3 and Qwen3.5 gain at batches 1 and 2 with every pair above 1.06. OLMoE gains 1.059× at batch 1, with all 11 pairs between 1.048 and 1.064 (e2e2) |
| 4. A GSM8K subset and greedy agreement show no accuracy loss beyond noise | **Met** for Qwen3's GSM8K; OLMoE and Qwen3.5 have no task score. Greedy outputs diverge at near-ties, as expected, and about as often as with Triton. The one large Qwen3 divergence is ordinary rounding (§2.14) |

The end-to-end runs' own pre-set checks failed in a few places, each explained where it is reported (§2.13, §2.15); e2e4's all passed. Every failure falls in cells where both arms run identical kernels, or comes from e2e1's one slow deployment or e2e2's preemption.

### 9.3 Not yet validated

- Tensor parallelism, expert parallelism and data parallelism. They are deliberately unsupported.
- The warmup fix for mid-inference compiles as a vLLM change. It is tested only inside our harness (§2.15).
- OLMoE's and Qwen3's cutoffs on recorded routing above 1 token.
- SM90 parts other than the H100, and FlashInfer versions other than patched 0.7.6.post1, including the port onto main.

---

## 10. Development and run workflow

- **No builds:** the Modal image in [`frost_integration/modal_app.py`](../frost_integration/modal_app.py) starts from the official pinned vLLM wheel with FlashInfer 0.7.6.post1. It applies both exported patches to the installed packages, and the vLLM patch also to a sparse checkout of vLLM's tests at the pin.
- **Launching:** deploy once, then spawn a plan on the deployed app, so the job outlives the local client. `$MP` is the Python of the Modal CLI's environment:

```
modal deploy -m frost_integration.modal_app
FROST_RUN=<run> $MP -m frost_integration.modal_app <plan>
```

| Plan | What it runs | GPU |
|---|---|---|
| `feas1` | FlashInfer's tests for the patch, then the shared-weight timing sweep (§2.10) | H100 |
| `hybrid1` | vLLM's tests for the backend and for CuTeDSL, then the same-tactic sweep (§2.11) | H100 |
| `cutoffs1` | The backend timed through vLLM against CuTeDSL (§2.12) | H100 |
| `e2e_prepare` | Stages OLMoE, Qwen3-30B-A3B and GSM8K, with download checks | None |
| `e2e_check` | Imports, engine arguments and request plans | None |
| `e2e_smoke`, `e2e` | One or five alternating repetitions per model, OLMoE then Qwen3 (§2.13) | H100 |
| `e2e_tactics_smoke`, `e2e_tactics` | OLMoE autotuned with tactics recorded, a pinned store built from them, then OLMoE serving it (§2.15) | H100 |
| `e2e_prepare_qwen35`, `e2e_qwen35_fit`, `e2e_qwen35`, `e2e_qwen35_capped` | Qwen3.5 staging (CPU), a one-repetition fit check, and the comparison; the capped plan (used for e2e4) limits the container to 40 minutes, cache restore included (§2.16) | H100 except staging |

The numerics study has its own app: `modal deploy -m frost_integration.numerics.modal_app`, then the `check` (CPU) and `run` (one H100) plans (§2.14).

The tests also run attached: `modal run -m frost_integration.modal_app --plan cpu` for the selection and policy tests without a GPU, or `--plan gpu` for the kernel and selection tests on one H100.

- **Volumes:** results go to `<run>/<function>` on `h100-moe-profiling-out` and are then copied into `h100_profiling/results/<run>/`. `h100-moe-profiling-cache` holds compile caches. `frost-e2e-weights` holds the staged checkpoints and GSM8K.
- **End-to-end harness:** [`frost_integration/e2e/`](../frost_integration/e2e/), reusing Srikar's request bank and metrics unchanged. A worker extension in it counts Frost and CuTeDSL calls inside and outside graph capture.
- **GPU time for this design (measured):** feas1 about 10 minutes, hybrid1 about 12, cutoffs1 about 10, and e2e1's smoke and full runs 11 and 48: about 1.5 H100-hours, roughly $6.50 at $4.29/h. The follow-ups cost about $9.00 more: num1 $1.53, e2e2 with its smoke run about $3.90, e2e3 about $1.54, and e2e4 about $2.00.
- **Project rule:** confirm each job's configuration and estimated cost before launching.

---

## 11. Status and remaining work

The end-to-end comparisons on OLMoE, Qwen3 and Qwen3.5, and the follow-ups on numerics and tactics, are done (§9.1). Remaining, in order:
1. **FlashInfer pull request (critical path),** targeting FlashInfer main. A local port (`frost-gated-weight-group-main`) exists; its test status is unverified. vLLM can't use the backend until a FlashInfer release includes the change and vLLM's pin moves to it.
2. **vLLM pull request,** opened as a draft that names the FlashInfer dependency. Once the pin moves, `has_flashinfer_frost_moe()` makes the backend selectable.
3. **The warmup fix upstream** (§8, item 6): report the autotune-cache compile problem with its evidence, and propose a dummy forward per token bucket in vLLM's warmup (§2.15).
4. **The unexplained observations in §12:** stock diverging across deployments with pinned tactics, OLMoE's time-to-first-token pattern, and e2e1's slow deployment.

Also open: recorded routing for OLMoE's and Qwen3's cutoffs, and merging this report into the unified PhaseMoE report with Srikar.

---

## 12. What is verified and what is not

| Claim | Status |
|---|---|
| Frost layout `[up; gate]`, I padded to 128; constraints H % 128, I % 32 | Read in source (FlashInfer 0.7.8rc3 `prepare.py`; backend identical in 0.7.6.post1) |
| vLLM's CuTeDSL conversion builds the 32-row `[up \| gate]` interleave, and `flashinfer_frost` converts identically | Read in source (vLLM pin and patch); asserted by a selection test |
| Frost reads `[up G \| gate G]` rows through `gated_weight_group_size` with FMA tactics only | Read in source (FlashInfer patch); tested on H100 (feas1) |
| On unpatched FlashInfer, `flashinfer_frost` cannot be selected | Read in source (`has_flashinfer_frost_moe()`); asserted by a selection test |
| vLLM `FLASHINFER_CUTLASS` and FlashInfer `CutlassBf16Config` both use canonical `[up; gate]` (design A) | Read in source (vLLM pin; FlashInfer 0.7.6.post1) |
| Frost accepts 1 ≤ T ≤ `max_num_tokens` ≤ 8 | Read in source; T = 16/32 rejected in run2 (measured) |
| `MoELayer`, `MoEWeightPack`, `MoEActivationPack`, `FrostLowLatencyConfig` exist in 0.7.6.post1 | Read in source |
| Frost backend directory identical in 0.7.6.post1 and 0.7.8rc3 | Checked with `diff -rq` |
| vLLM pins FlashInfer 0.7.6.post1 | Read in source (`requirements/cuda.txt`) |
| vLLM at the pin has no Frost, Colonels or `MoELayer` usage | Searched the source |
| vLLM's FlashInfer autotune runs one dummy forward at `max_num_batched_tokens` | Read in source (`kernel_warmup.py`) |
| `is_flashinfer_autotuning()` exists | Read in source (`vllm/utils/flashinfer.py`) |
| `MoELayer` cross-times candidates with CUDA graphs when more than one is eligible; Frost pools key on exact T; `tune_max_num_tokens` defaults to 8192 | Read in source (0.7.6.post1 `layer.py`, `api.py`) |
| Frost ignores `MoEActivationPack.output` and allocates its output | Read in source for stock 0.7.6.post1 (only Prims-TS honors it); the §2.10 patch makes finalized BF16/FP16 Frost write it in place (measured) |
| Frost on CuTeDSL's interleaved weights is bitwise identical to stock Frost and allocates nothing | Measured (feas1: 2,016 of 2,016 forced-tactic outputs; pointer-equal tensors) |
| Its latency matches stock Frost within ±2% | Measured in 19 of 21 cells; both misses are in cells where the autotuned tactics differ (cause inferred) |
| With the tactic pinned, the shared layout has no measurable cost | Measured (hybrid1): medians 0.994–1.011 over 27 cells; 3 single-group misses in both directions |
| The Frost + CuTeDSL backend passes vLLM's kernel tests on H100 | Measured (hybrid1: backend 45/45, selection 70/70, CuTeDSL 35/35) |
| The backend adds no measurable overhead over the raw Frost kernel, and matches CuTeDSL at 16–8,192 tokens | Measured (cutoffs1, CUDA-graph replay) |
| Cutoffs OLMoE 1, Qwen3 2, Qwen3.5 3 | Measured (cutoffs1 plus three kernel runs); OLMoE and Qwen3 above T1 on uniform routing only |
| Frost speed, determinism and error; CUTLASS vs CuTeDSL at T ≤ 8; tactics vary by T; Frost captures in CUDA graphs | Measured (run1, run2) |
| Frost-vs-CUTLASS crossovers for olmoe, qwen3, qwen35 (§2.9) | Measured (run3, one card, uniform routing) |
| Crossovers for dsv3 and mixtral (§2.6) | **Estimated** across cards and versions |
| CUTLASS and Triton vs CuTeDSL at T = 16–8,192 | Measured (run3) |
| CUTLASS BF16 is not bitwise deterministic | Measured (run3); cause unverified |
| End-to-end gain and break-even for design A (§2.9) | **Estimated** from layer times; design A was dropped before any end-to-end run |
| Frost + CuTeDSL end to end: decode 1.070× and 1.069× faster per token at Qwen3 batches 1 and 2; parity above the cutoff and at prefill; identical KV cache; GSM8K 96.0% vs 96.8% | Measured (e2e1, one H100, five pairs from three deployments per arm) |
| OLMoE at batch 1: 1.059× autotuned and 1.065× pinned | Measured (e2e2: 11 pairs all between 1.048 and 1.064; 5 pairs at 1.063–1.077); e2e1's smaller run gave 1.056× |
| e2e1's slow Frost deployment (1.60–1.63 ms at OLMoE batch 1) | Measured; it did not recur in e2e2, and tactics move Frost by only about 1%, so its cause is **unverified** |
| FlashInfer's managed autotune cache causes CuTeDSL compiles during inference | Measured (e2e smoke run). Root cause read in source: on a hit, only the 2,048-token warmup's tactic compiles. A dummy forward per bucket fixed it in e2e2. Production restarts being affected is inferred |
| FlashInfer's autotuner is unstable across deployments | Measured (e2e2: no CuTeDSL bucket had one tactic in all 12 deployments; Frost's batch-1 tactic split three ways); its effect on Frost's speed is about 1% |
| Cross-deployment greedy reproducibility | Measured: within a process, both arms are bitwise reproducible in every run. Qwen3 and Qwen3.5 are reproducible across deployments in both arms, Qwen3.5's Frost even with a different batch-1 tactic in each deployment. On OLMoE, Frost agreed more often when tactics were shared (80% vs 63%; 83/83 pinned). Stock was 541/541 across 12 tactic sets in e2e2, but diverged on 35 of 86 pairs in e2e1 and on 26 of 86 with pinned tactics. The cause of OLMoE's divergence in either arm is **unverified** |
| OLMoE's time to first token favors the Frost arm in nearly every cell of three runs | Measured; cause **unverified**, since prefill runs identical kernels |
| e2e1's 3-nat Qwen3 greedy divergence is ordinary rounding at a near-tie | Measured (num1: a 0.25-nat margin; Triton flips the same way) |
| The layout patch and the vLLM wrapper are bitwise identical to stock Frost on real decode inputs | Measured (num1: 5,088 of 5,088 calls; 3,072 of 3,072 across 16 tactics) |
| Frost's error against float64 lies between CuTeDSL's and Triton's, with its extra error from combining expert outputs | Error measured (num1: medians 2.73e-3, 3.08e-3, 3.83e-3; per expert Frost equals CuTeDSL); the source of the extra error is inferred |
| Qwen3.5-35B-A3B end to end: fits on one H100; 1.066× and 1.076× faster per token at batches 1 and 2; parity above the cutoff and at prefill; identical memory | Measured (e2e3 and e2e4: 76,703 of 81,559 MiB, 487,424 KV-cache tokens; five pairs from three deployments per arm) |
| Qwen3.5's cutoff of 3 acts as 2 in graph mode | Measured (e2e4: Frost captured only at sizes 1 and 2) |
| The saved time per token matches the layer-level prediction on all three models | Measured (e2e1, e2e4) against run2 and cutoffs1 layer times |
| Model memory figures (§1) | **Estimated** from configs, except Qwen3.5's fit (measured) |
| Backend selection and policy tests | Passed on Modal CPU and on H100 (hybrid1) |
| Frost tuning inside vLLM's autotune context keys correctly | Measured: hybrid1 confirms Frost runs at every size up to the cutoff under `autotune(True)`. e2e2 recorded one Frost entry per batch size in FlashInfer's store, and deployments serving a pinned copy left it unchanged |
| How much of Frost's startup cost is compilation | Partly: Frost adds 9–12 s to vLLM startup (e2e1); the split between compilation and tuning is **unverified** |
| The FlashInfer port onto main passes its tests | **Unverified** |
| The narrowed compile gate lets Qwen3.5 run while still catching MoE compiles | Measured (e2e4: recorded the non-MoE compile in each deployment without failing; no CuTeDSL compile occurred) |
| Behavior under TP > 1, EP or DP | Not supported, deliberately |

---

## 13. Research directions

The integration is an engineering deliverable. The research question is where the remaining inefficiency is and whether a new kernel can capture it.

### What the data says

- **At 1–2 tokens, the best kernels are at the floor.** No BF16 schedule can win meaningfully there; only reading fewer bytes can.
- **The gap is at about 4–16 tokens when tokens share experts.** Per-route kernels (Frost, Colonels' GEMV) re-read shared experts, while grouped kernels have higher fixed cost. On qwen35 at T8, with controlled sharing, the best arm was 35 µs vs a 22 µs floor when 8 distinct experts were active. It was 37% above the floor at 16 distinct, 18% at 32 and 6% at 64 ([overlap sweep](../h100_profiling/results/run2/figures/overlap_sweep.png)).
- **Real decode routing shares little.** Real Qwen3.5 batches of 8 tokens averaged about 54 distinct experts of 64 routes, leaving about 5–8%. The high-overlap step-1 batches averaged about 31.
- **At T ≥ 16 under uniform routing**, Colonels' tensor-core path is within 3–5% of the floor.
- **Choosing among existing kernels by overlap was weak on Srikar's RTX 4060 study:** an oracle choice saved 0.96 µs per call on varied decode ([vllm_main_integration README](../vllm_main_integration/README.md)). Selection alone is not a contribution; a kernel that changes the cost curve could be.
- **Selection has to happen on the GPU.** vLLM replays fixed graphs, so a per-batch choice must be made by the device: an in-kernel switch, or CUDA graph conditional nodes.

### Candidate directions and their cheapest first experiment

| Direction | Idea | First experiment (cheap) | Main risk |
|---|---|---|---|
| **1. Kernel for speculative-decoding verification** (top pick) | The draft tokens from one request route to similar experts, so verification batches of 4–8 tokens share heavily, which is exactly the regime with 20–40% headroom | Turn on speculative decoding with Qwen3-30B-A3B in vLLM, log router choices, and count distinct experts per verification batch | Prior work on MoE kernels for verification has not been checked yet |
| **2. Fast batch-invariant MoE** | A token's output doesn't depend on its batch neighbors; this matters for RL rollout/training consistency. vLLM's batch-invariant mode uses slow kernels. Frost's ordered FP32 combine is a starting point | Feed one token through Frost, CUTLASS and CuTeDSL inside different batch mixes and check whether the output bits match | Some speed must be traded; measuring that trade-off is part of the result |
| **3. Lossless weight compression decoded in-kernel** | BF16 exponents compress losslessly by about 30% (DFloat11, ZipNN); in a memory-bound kernel the decode is affordable, giving bit-exact outputs with fewer bytes | Measure exponent entropy of OLMoE and Qwen3 expert weights to bound the savings | DFloat11 already covers dense layers; decode cost grows with T |
| **4. Prefetch the next layer's experts during attention** | Predict the next layer's experts from the current hidden state and start streaming them while attention runs | Measure HBM bandwidth utilization during attention and norms at batch 1–2 | Hardest option: cross-kernel overlap or a persistent kernel; mispredictions waste bandwidth |

**A combined concrete kernel:** start from Frost (simple, deterministic, already at the floor for T1). Make it **expert-major**: deduplicate experts within the batch, stream each expert's weights once, and apply them to every token routed to it, keeping Frost's ordered FP32 combine. Its cost should then scale with distinct experts rather than routes. Its target is the overlap envelope above, and its natural test workloads are speculative-decoding verification and batch-invariant serving. Do a novelty check against Frost's newer grouped work and Colonels' recent tactics first. The Frost backend from this report becomes the vehicle for integrating it into vLLM.

---

## 14. References

**This repository**
- Run1 (vLLM backends vs floor): [`h100_profiling/README.md`](../h100_profiling/README.md), [`results/run1/summary.md`](../h100_profiling/results/run1/summary.md)
- Run2 (Frost, Colonels and CuTeDSL on independent H100s): [`results/run2/README.md`](../h100_profiling/results/run2/README.md), [`results/run2/summary.md`](../h100_profiling/results/run2/summary.md), [`results/run2/summary.json`](../h100_profiling/results/run2/summary.json)
- Run3 (one card, decode through prefill): [`results/run3/summary.md`](../h100_profiling/results/run3/summary.md)
- This design's runs: [`results/feas1/`](../h100_profiling/results/feas1/), [`results/hybrid1/`](../h100_profiling/results/hybrid1/), [`results/cutoffs1/`](../h100_profiling/results/cutoffs1/), [`results/e2e1/`](../h100_profiling/results/e2e1/), [`results/num1/`](../h100_profiling/results/num1/), [`results/e2e2/`](../h100_profiling/results/e2e2/), [`results/e2e3/`](../h100_profiling/results/e2e3/), [`results/e2e4/`](../h100_profiling/results/e2e4/)
- The backend: [`frost_integration/vllm-flashinfer-frost.patch`](../frost_integration/vllm-flashinfer-frost.patch), [`frost_integration/flashinfer-frost-gated-weight-group.patch`](../frost_integration/flashinfer-frost-gated-weight-group.patch), the Modal launcher [`frost_integration/modal_app.py`](../frost_integration/modal_app.py), the end-to-end harness [`frost_integration/e2e/`](../frost_integration/e2e/), and the numerics study [`frost_integration/numerics/`](../frost_integration/numerics/)
- Srikar's serving protocol, request bank and metrics, reused by the end-to-end harness: [`cross_hardware_validation/`](../cross_hardware_validation/)
- Harness: [`h100_profiling/arms.py`](../h100_profiling/arms.py) (`frost_arm`, `vllm_layer`, `canonical_w13`), [`run.py`](../h100_profiling/run.py), [`timing.py`](../h100_profiling/timing.py), [`trace.py`](../h100_profiling/trace.py), [`modal_app.py`](../h100_profiling/modal_app.py)
- Earlier feasibility review: [`reports/h100-moe-gemm-feasibility.md`](h100-moe-gemm-feasibility.md)
- PhaseMoE on pinned vLLM main (protocol, overlay, test patterns): [`vllm_main_integration/`](../vllm_main_integration/)

**vLLM `349acd674cd14ca3e41774ebf9e6b134bb35bd07`**
- `vllm/model_executor/layers/fused_moe/oracle/unquantized.py`: backend enum, priority list, mapping, weight conversion
- `vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py`: `_setup_kernel`, `process_weights_after_loading`, `apply`
- `vllm/model_executor/layers/fused_moe/experts/flashinfer_cutedsl_sm90_moe.py`: `FlashInferCuteDSLSm90Experts`, the parent class
- `vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py`: `FlashInferExperts`, design A's parent class
- `vllm/model_executor/layers/fused_moe/experts/trtllm_bf16_moe.py`: the monolithic, copy-free pattern
- `vllm/model_executor/layers/fused_moe/modular_kernel.py`: modular and monolithic interfaces
- `vllm/model_executor/layers/quantization/utils/flashinfer_utils.py`: `swap_w13_to_w31`, the CuTeDSL interleave
- `vllm/model_executor/warmup/kernel_warmup.py`: FlashInfer autotune flow
- `vllm/utils/flashinfer.py`: `is_flashinfer_autotuning`, `has_flashinfer_*` helpers
- `vllm/config/kernel.py`: `InTreeMoEBackend`, `moe_backend` docs
- `tests/kernels/moe/test_flashinfer_cutedsl_sm90_moe.py`, `test_unquantized_backend_selection.py`
- `requirements/cuda.txt`: `flashinfer-python==0.7.6.post1`

**FlashInfer 0.7.6.post1 (`flashinfer/fused_moe/`)**
- `api.py`: `FrostLowLatencyConfig`, `CutlassBf16Config`, `MoEConfig`, `MoEActivationPack`, `MoEWeightPack`, `ExecutionConfig`
- `layer.py`: `MoELayer` (winner cache, eligibility, cross-backend timing)
- `backends/frost_low_latency/prepare.py`, `runner.py`: weight contract, accepted shapes, tactics, packing
- `backends/frost_low_latency/fma/bf16/fma_fc1.py`: Frost's FC1, where our patch maps grouped rows
- `prepare.py`: `prepare_cutlass_bf16_weights` (design A)
