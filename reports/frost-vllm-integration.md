# Integrating FlashInfer Frost into vLLM on H100

**Findings, design decision and implementation guide**

December 15, 2026 · branch `david` · target: working opt-in backend by Friday, December 18, 2026

This document is written to be self-contained. A person or another model should be able to read it, without the conversation that produced it, and implement the backend. It covers what we measured, what we read in the source code at pinned revisions, which design we chose and why, a file-by-file implementation spec, a validation plan, the open risks, and what to do after Friday.

Every claim is labeled by how we know it:

- **Measured**: from our H100 runs (run1, run2, run3). Raw data is in [`h100_profiling/results/`](../h100_profiling/results/).
- **Read in source**: read directly in vLLM `349acd674cd14ca3e41774ebf9e6b134bb35bd07` or FlashInfer `0.7.6.post1` (also cross-checked against `0.7.8rc3`).
- **Estimated**: derived by arithmetic from measured or published numbers. The method is stated.
- **Unverified**: plausible but not yet checked. Each one is listed in [section 12](#12-what-is-verified-and-what-is-not).

---

## 0. Summary

**What to build:** an opt-in vLLM MoE backend, `--moe-backend flashinfer_frost`, for BF16 models on H100 (SM90). For small batches it runs FlashInfer's **Frost** low-latency kernel. For larger batches, including prefill, it runs FlashInfer's **CUTLASS** fused MoE. Both kernels read **one shared copy** of the expert weights.

**Why Frost:**
- Frost's expert block is **1.14–1.18× faster than vLLM's default CuTeDSL backend at 1 token** on OLMoE, Qwen3-30B-A3B and Qwen3.5-35B-A3B shapes. It passed the 5% acceptance test on all four cards. It is 1.09× faster on DeepSeek-V3 at 1 token (2 of 2 cards). (measured)
- It is **bitwise deterministic**: 6,400 of 6,400 replays were identical. Its error against an FP32 reference is 0.0037–0.0038, close to CuTeDSL's 0.003. (measured)
- It already ships in **FlashInfer 0.7.6.post1, the version vLLM pins**, so no dependency bump is needed. Frost's backend directory is byte-identical between 0.7.6.post1 and 0.7.8rc3. (read in source)
- Colonels matches Frost at 1–2 tokens. But it is nondeterministic (0 of 9,600 identical replays) and needs FlashInfer ≥ 0.7.8rc1, which is not yet a stable release.

**Why CUTLASS is the fallback:**
- Frost rejects batches larger than 8 tokens, so the backend needs a second kernel.
- That kernel must read the weights in the same memory layout, or vLLM would need two copies. For Qwen3-30B-A3B that means 58 GB becoming 116 GB, which doesn't fit on an 80 GB H100.
- FlashInfer CUTLASS uses exactly Frost's layout (`[up; gate]`, row-major) whenever the intermediate size is a multiple of 128, which covers every model we target. vLLM already has the conversion code for it. (read in source)

**Biggest risk, now measured (run3, [section 2.9](#29-run3-one-card-decode-through-prefill)):** the CUTLASS expert block is **5–29% slower than CuTeDSL at prefill sizes** (1,024–8,192 tokens), worst on OLMoE at 8,192. From 16 to 256 tokens it is within 3% (about 2% faster). So design A trades first-token latency for decode latency. For Qwen3-30B-A3B at batch 1, the decode saving repays a 1,024-token prompt's extra expert time after about 6 output tokens, and an 8,192-token prompt's after about 47 (estimate from layer times). The end-to-end run (§9.3) has to confirm this.

**Second finding from run3:** vLLM's CUTLASS BF16 path is **not bitwise deterministic** (0 of 50 identical replays at almost every T ≥ 2; differences up to 0.012). CuTeDSL, Triton and Frost were identical in every replay. So design A is deterministic only at T ≤ cutoff, whereas today's default is deterministic everywhere.

**Measured Frost cutoffs over CUTLASS** (largest T passing the 5% test): OLMoE 3, Qwen3-30B-A3B 4, Qwen3.5-35B-A3B 8. The backend's default policy now uses these ([section 7.4](#74-threshold-policy)).

**Status:** the backend is implemented on vLLM branch `phasemoe/frost-349acd6` and exported as [`frost_integration/vllm-flashinfer-frost.patch`](../frost_integration/vllm-flashinfer-frost.patch). Its CPU-runnable tests pass on Modal; the GPU tests have not run yet.

**Direction change after run3: Frost + CuTeDSL with one shared copy** ([section 2.10](#210-shared-weights-frost-reading-cutedsls-layout-feasibility-run)). A small FlashInfer patch lets Frost read CuTeDSL's interleaved weights in place. On one H100 it was bitwise identical to stock Frost across every tactic and allocated no extra memory. It also matched stock Frost's latency and kept its wins over CuTeDSL at small T (measured). This avoids design A's prefill slowdown and nondeterminism. The backend has been reworked accordingly: `FlashInferFrostExperts` now subclasses vLLM's SM90 CuTeDSL experts, reuses their weight conversion, and writes Frost's output in place. It is on vLLM branch `phasemoe/frost-cutedsl-349acd6`, and the exported patch above is updated (design A stays on `phasemoe/frost-349acd6`). Its vLLM tests pass on one H100, and the vLLM CuTeDSL tests still pass. With the tactic pinned, the shared layout costs nothing measurable ([section 2.11](#211-the-reworked-backend-on-one-h100-tests-and-same-tactic-parity-hybrid1)). Timed through vLLM, the backend adds no overhead over the raw kernel, and it matches CuTeDSL from 16 to 8,192 tokens. Its default cutoffs are OLMoE 1, Qwen3 2 and Qwen3.5 3 tokens; recorded decode routing lowered Qwen3.5's ([section 2.12](#212-cutoffs-from-the-backend-itself-cutoffs1)). End to end in vLLM on one H100, it decodes 5.6% faster per token at batch 1 on OLMoE, and 7.0% and 6.9% faster at batches 1 and 2 on Qwen3-30B-A3B (inter-token latency 5.4%, 6.5% and 6.5% shorter). Larger batches and prefill are unchanged, memory use is identical, and GSM8K accuracy holds (96.0% stock, 96.8% Frost; [section 2.13](#213-end-to-end-through-vllm-e2e1)). Sections 5–9 below still describe design A.

**Second risk:** Frost needs autotuning at every token count it will serve, because its best kernel variant changes with batch size (measured). vLLM's FlashInfer warmup tunes only once, at `max_num_batched_tokens`, so Frost would never be tuned (read in source). The fix is small: inside that same warmup pass, tune Frost on the first 1…N rows of the dummy batch ([section 7.6](#76-autotuning-hook)).

**Expected end-to-end effect** (estimate): about 0.1 ms of expert time saved per decode step for OLMoE and about 0.3 ms for Qwen3-30B-A3B at batch 1. That is likely a **low-single-digit percent** improvement in inter-token latency at batch 1–2, shrinking as the batch grows. **Measured** with the Frost + CuTeDSL backend ([section 2.13](#213-end-to-end-through-vllm-e2e1)): 0.089 ms (5.4% of the step) for OLMoE and 0.288 ms (6.5%) for Qwen3-30B-A3B at batch 1, so the time saved matches the estimate, and the percentage is higher than guessed.

**Size and cost:**
- About 150–250 lines of Python in vLLM plus about 100–150 lines of tests. It is Python-only, so it can run as an overlay on the official pinned vLLM wheel without building vLLM.
- About 2–4 H100-hours on Modal, roughly $9–17 at $4.29/h.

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
| **Backend oracle** | vLLM code that picks the MoE kernel class at model load time. |
| **Modular experts** | vLLM's standard experts interface. It receives `topk_ids` and `topk_weights` and writes into a caller-provided `output` buffer. |
| **CUDA graph** | A recording of GPU launches that is replayed without running Python. vLLM records one graph per padded batch size. |

### Shapes and models

| Shape key | Model | E | k | H | I | Layers | Routed-expert bytes (BF16) | Fits one H100 in BF16? |
|---|---|---|---|---|---|---|---|---|
| `olmoe` | OLMoE-1B-7B | 64 | 8 | 2048 | 1024 | 16 | 12.9 GB (est.) | Yes, easily |
| `qwen3` | Qwen3-30B-A3B | 128 | 8 | 2048 | 768 | 48 | 58.0 GB (est.) | Yes, with about 10–15 GB left for KV cache |
| `qwen35` | Qwen3.5-35B-A3B | 256 | 8 | 2048 | 512 | — | — | Roughly 70 GB total; probably not usable |
| `mixtral` | Mixtral-8x7B | 8 | 2 | 4096 | 14336 | 32 | 90.2 GB (est.) | No |
| `dsv3` | DeepSeek-V3 | 256 | 8 | 7168 | 2048 | 61 | ≫ 80 GB | No |

Bytes are estimated as layers × E × 3·H·I × 2 bytes. **End-to-end work on one H100 should therefore use OLMoE and Qwen3-30B-A3B.** The other shapes are covered only by layer-level benchmarks.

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

Before run3 there was no same-card Frost-vs-CUTLASS measurement. The estimate multiplies the same-card ratio Frost/CuTeDSL (run2) by the same-card ratio CuTeDSL/CUTLASS (run1). It mixes two cards and two FlashInfer versions for CuTeDSL; in one cell, run1 showed CuTeDSL 14% slower under 0.7.8rc3 than under 0.7.6.post1. **Treat these numbers as a starting point and confirm them on one card** ([section 9.2](#92-same-card-layer-benchmark-first-gpu-task-about-25-minutes)).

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

This is also the starting point for the research direction in [section 13](#13-after-friday-research-directions).

### 2.8 Cost of copying the output

vLLM's modular interface hands the kernel an `output` buffer, but Frost allocates its own output tensor, so the backend must copy. Run2 measured the same copy on Colonels (about 1.5 µs): **3.5–5.2% at T1** on the small shapes, 2.0–3.9% at T2, 1.2–1.8% at T4, and about 1% at T8. (measured) [Section 6](#6-design-options) covers how to remove it later.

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

**Tactics (measured):** Frost's chosen tactic changes with T on every shape. For example, OLMoE picks `('ffma', 2, 2)` at T1, `('ffma', 1, 1)` at T2–3 and `('ffma', 4, 1)` at T4. This confirms that the autotuning hook (§7.6) must tune every T.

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

- **The gains match the layer-level prediction.** From expert-block times, §9.3 predicted 0.11 ms saved per step for OLMoE and 0.28 ms for Qwen3 at batch 1. The measured savings are 0.089 and 0.288 ms.
- **Above the cutoff, both arms run the same CuTeDSL kernels, and the ratios sit within 0.6% of 1.** These cells act as a placebo, showing the decode measurement is unbiased.
- **Qwen3 is very stable.** Its c=1 pairs span only 1.066–1.072, with a deployment spread of 0.1%. Throughput rises from 217.8 to 232.2 tok/s at c=1 (1.066) and from 334.5 to 354.8 at c=2 (1.064).
- **OLMoE gains in four of five pairs.** Those four are at 1.029 or above, and the fifth is 0.992. Frost's middle deployment ran slower at c=1 (1.596 and 1.633 ms, against 1.539–1.553 ms in the other two). The cause is unverified. One candidate is that its startup tuning picked a slower Frost tactic, since each deployment tunes on its own.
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
- **The exception is a Qwen3 prompt at token 53.** There Frost inserted a token with probability 0.95 that stock gave at most 0.44 (stock's own pick had 0.56). That is a swing of at least 3 nats on the same token prefix. Earlier in that output, the two arms' chosen-token log-probabilities differed by at most 0.19 nats. The cause has not been investigated. It could be numerics differences compounding over 53 decode steps, or a real error. Replaying that prompt against an FP32 reference would show which arm is closer.

**Determinism (measured):**
- **Within a deployment,** both arms reproduce their greedy outputs bitwise at c=1: 21 of 21 repeated pairs for stock and 24 of 24 for Frost, on both models.
- **Across deployments,** Qwen3 is identical in both arms (86 of 86 and 83 of 83 pairs). OLMoE is not, in either arm: 51 of 86 stock pairs and 47 of 83 Frost pairs match.
- Every deployment tunes its tactics from scratch (see below), which is the likely cause (inferred). Either way, Frost doesn't make vLLM less reproducible than it is today.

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

Against §9.5, criterion 3 is met: ITL improves at batch 1–2, and the size is reported with its uncertainty. Criterion 4 is met for Qwen3; OLMoE has no task score.

Cost: about 48 minutes of one H100 for the full run plus 11 for the smoke run, about $4.20 in total.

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
| Model load | Once | Backend chosen; weights converted | Conversion is a half-swap: reuse CUTLASS's branch |
| Profiling / dummy runs | A few times | Eager forward passes with fake data | First calls to `apply`; safe place for lazy setup |
| FlashInfer autotune (`kernel_warmup.py`) | **One dummy forward at `max_num_batched_tokens`** inside `fi_utils.autotune(...)` | FlashInfer ops tune their buckets | Frost never sees this T, so it must be tuned explicitly ([§7.6](#76-autotuning-hook)) |
| CUDA graph capture | Once per capture size | `apply` runs once per size and its launches are recorded | The `if T <= threshold` branch is decided here |
| Serving | Every step | The graph replays and Python does not run | The branch costs nothing at runtime |

**The key implication:** a choice based on `hidden_states.shape[0]` is free, because every batch size gets its own graph. A choice based on *which experts were picked* (overlap) is impossible this way, since only the GPU knows that at replay time.

### 3.3 Modular vs monolithic experts

- **Modular** (`mk.FusedMoEExpertsModular`): receives top-k ids and weights and writes into `output`. CuTeDSL and CUTLASS use it. **Use this for Friday.**
- **Monolithic** (`mk.FusedMoEExpertsMonolithic`): receives router logits. If `supports_precomputed_routing()` is true, `apply_precomputed_routing(...)` takes top-k ids and weights and **returns a tensor**, which would avoid the output copy. vLLM's TRT-LLM BF16 backend (`experts/trtllm_bf16_moe.py`) is the example. It needs more plumbing, so leave it as a follow-up.

### 3.4 Facts about the pin

- `requirements/cuda.txt` pins `flashinfer-python==0.7.6.post1`.
- The backend strings live in `InTreeMoEBackend` in `vllm/config/kernel.py`; `validate_moe_backend` rejects unknown names.
- vLLM at the pin contains **no** reference to Frost, Colonels or FlashInfer's `MoELayer`. This would be the first use of FlashInfer's unified MoE API in vLLM.
- `vllm/utils/flashinfer.py` provides `is_flashinfer_autotuning()`, which returns `AutoTuner.get().is_tuning_mode`. That is the hook this design uses.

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
- The pack has an `output=` field, but **only Prims-TS writes into it. Frost allocates its own output**, which is why the copy in §2.8 is needed.

**Winner selection in `MoELayer.__call__`**
- Each call computes the eligible runners: those that support the routing mode and `accepts()` this batch.
- Winners are cached per `(bucket, mode, eligible)`. If any eligible runner is Frost, the bucket is the **exact T**.
- If only one runner is eligible, it calls `AutoTuner.choose_one` for the tactic and does no cross-backend timing.
- If **more than one** runner is eligible, it **times them with `bench_gpu_time(use_cuda_graph=True)`** on the first call for that bucket. That must not happen during vLLM's graph capture, which is the main hazard for design B in §6.

**Other limits**
- `ExecutionConfig.tune_max_num_tokens` defaults to 8192, and `MoELayer` raises if T exceeds it. That only matters if prefill-sized batches go through `MoELayer`, as in design B.
- The output is a fresh `[T, H]` BF16 tensor per call. Workspaces are allocated with `torch.empty` per call, which is fine under graph capture.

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

## 5. Weight layouts and memory: why the fallback must be CUTLASS

| Consumer | `w13` layout expected | Same bytes as Frost? |
|---|---|---|
| vLLM checkpoint / Triton | `[gate; up]`, `[E, 2I, H]` | No (halves swapped) |
| vLLM `FLASHINFER_CUTEDSL` (Hopper) | `[up 0:32 \| gate 0:32 \| up 32:64 \| …]` interleave (`interleave_w13_up_gate_for_flashinfer_cutedsl_sm90`) | No |
| vLLM `FLASHINFER_CUTLASS` | `swap_w13_to_w31(w13)` → `[up; gate]`, contiguous | **Yes**, when `I % 128 == 0` |
| FlashInfer `CutlassBf16Config.prepare_weights` | Canonical `[up, gate]`, consumed "directly, no physical reordering" | **Yes**, when `I % 128 == 0` |
| FlashInfer Frost | `[up; gate]`, I padded to a multiple of 128 | — |

`w2` is `[E, H, I]` for all of them. `swap_w13_to_w31` is `x.reshape(-1, 2, I, H).flip(1).reshape(x.shape)`; `flip` copies, so the result is contiguous.

With the FlashInfer patch in §2.10, Frost also reads the CuTeDSL interleave in place: register CuTeDSL's `w13` and `w2` with `gated_weight_group_size=32` (requires `I % 128 == 0`).

**Memory, for Qwen3-30B-A3B on one 80 GB H100:**
- One copy of the routed experts is about 58 GB. Two copies (Frost plus CuTeDSL) would be about 116 GB and **cannot fit**.
- Frost plus CUTLASS needs **0 GB extra**. The only temporary extra is one layer's converted `w13` (about 0.8 GB) during load.

OLMoE has room for two copies (about 26 GB), but a design that works only for small models isn't worth building.

---

## 6. Design options

| | **A. Dispatch in vLLM (recommended)** | B. Dispatch in FlashInfer's `MoELayer` | C. Frost + CuTeDSL | D. Wait for Colonels |
|---|---|---|---|---|
| How it works | New experts class subclasses vLLM's `FlashInferExperts` (CUTLASS). `apply` calls Frost when `T ≤ N`, otherwise `super().apply` | One `MoELayer` with candidates `(Frost, CutlassBf16)`, both views pointing at the same tensors; FlashInfer times both per T | Two weight layouts, choose by T | Upgrade FlashInfer to ≥ 0.7.8 and integrate Colonels |
| Extra memory | None | None | One full extra copy; none with the §2.10 FlashInfer patch | None |
| Large-T path | vLLM's existing, tested CUTLASS path, already tuned by vLLM's warmup | FlashInfer's unified CUTLASS runner (not the path vLLM uses today) | CuTeDSL (today's default) | Colonels |
| Graph-capture risk | Low: the Frost-only `MoELayer` never cross-times | **High**: the first call at each T cross-times with CUDA graphs, so every T must be warmed before capture | Low | Medium |
| Prefill limit | None | `tune_max_num_tokens` must be ≥ `max_num_batched_tokens` | None | — |
| Threshold | Set by hand from data (env override) | Picked automatically per card, but subject to timing noise (we saw Colonels' tuner flip tactics between cards) | By hand | Colonels' tuner |
| Determinism | Frost yes; CUTLASS **no** (run3) | Same | Both deterministic | **No** |
| Dependency change | None | None | None | Yes (pre-release) |
| Verdict | **Build this by Friday** | A good follow-up experiment | Rejected with two copies: does not fit Qwen3-30B. **Revived with shared weights (§2.10)** | After a stable 0.7.8 ships |

A clean reason to prefer A for the deadline: it changes only the small-T path. Everything above the threshold is exactly the existing `--moe-backend flashinfer_cutlass` behavior, which is already in vLLM and tested.

---

## 7. Implementation spec (design A)

### 7.1 Files to touch in vLLM

| File | Change |
|---|---|
| `vllm/config/kernel.py` | Add `"flashinfer_frost"` to `InTreeMoEBackend`, and a line in the `moe_backend` docstring |
| `vllm/model_executor/layers/fused_moe/oracle/unquantized.py` | Enum `FLASHINFER_FROST = "FlashInfer Frost"`; mapping `"flashinfer_frost"`; `backend_to_kernel_cls` branch; conversion branch identical to `FLASHINFER_CUTLASS`; **no change to `_get_priority_backends`** (opt-in only) |
| `vllm/model_executor/layers/fused_moe/experts/flashinfer_frost_moe.py` (**new**) | `FlashInferFrostExperts(FlashInferExperts)` |
| `vllm/utils/flashinfer.py` | `has_flashinfer_frost_moe()`: checks that `flashinfer.fused_moe` exports `FrostLowLatencyConfig`, `MoELayer`, `MoEWeightPack` and `MoEActivationPack` |
| `vllm/envs.py` | `VLLM_FLASHINFER_FROST_MAX_TOKENS` (int, unset means the default policy; `0` disables Frost, which is useful for A/B tests) |
| `tests/kernels/moe/test_flashinfer_frost_moe.py` (**new**) | See [§7.8](#78-tests) |
| `tests/kernels/moe/test_unquantized_backend_selection.py` | A selection case for the new backend |

Use `experts/flashinfer_cutedsl_sm90_moe.py` as the style template, and `tests/kernels/moe/test_flashinfer_cutedsl_sm90_moe.py` as the test template.

### 7.2 Oracle changes

The conversion branch should match CUTLASS's exactly:

```python
elif unquantized_backend in (
    UnquantizedMoeBackend.FLASHINFER_CUTLASS,
    UnquantizedMoeBackend.FLASHINFER_FROST,
):
    if moe_config.is_act_and_mul:
        w13_weight = swap_w13_to_w31(w13_weight)
```

It falls through to the final `return w13_weight.contiguous(), w2_weight.contiguous()`. `unquantized_round_up_hidden_size_and_intermediate_size` needs no new branch, because CUTLASS doesn't round. The support check in §7.7 rejects sizes Frost can't take without padding.

### 7.3 The experts class (sketch, not yet run)

```python
class FlashInferFrostExperts(FlashInferExperts):
    """BF16 MoE on H100: FlashInfer Frost for small batches, FlashInfer CUTLASS
    otherwise. Both read the same [up; gate] weights, so there is one copy."""

    def __init__(self, moe_config, quant_config):
        super().__init__(moe_config, quant_config)
        self.max_frost_tokens = frost_max_tokens(moe_config)
        self.frost_topk = moe_config.experts_per_token
        self._frost = None

    @staticmethod
    def is_supported_config(cls, moe_config, weight_key, activation_key, activation_format):
        supported, reason = FlashInferExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format)
        if not supported:
            return False, reason
        if moe_config.in_dtype != torch.bfloat16:
            return False, "Frost path supports bfloat16 only"
        if moe_config.activation != MoEActivation.SILU:
            return False, "Frost path supports SwiGLU only"
        if moe_config.has_bias:
            return False, "Frost path does not support expert biases"
        if any(v is not None for v in (moe_config.swiglu_limit,
                                       moe_config.swiglu_alpha, moe_config.swiglu_beta)):
            return False, "Frost path does not support clamped or scaled SwiGLU"
        if moe_config.moe_parallel_config.use_ep or moe_config.moe_parallel_config.tp_size > 1:
            return False, "Frost path supports a single unsharded rank"
        if moe_config.hidden_dim % 128 or moe_config.intermediate_size_per_partition % 128:
            return False, "Frost path needs hidden and intermediate sizes divisible by 128"
        if moe_config.experts_per_token > 32:
            return False, "Frost FMA path supports top-k <= 32"
        return True, None

    @staticmethod
    def _supports_current_device():
        p = current_platform
        return p.is_cuda() and p.is_device_capability(90) and has_flashinfer_frost_moe()

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return (weight_key, activation_key) == (None, None)

    def _frost_layer(self):
        if self._frost is None:
            from flashinfer.fused_moe import (BackendOptions, ExpertConfig,
                FrostLowLatencyConfig, MoEConfig, MoELayer, QuantConfig,
                RoutingConfig, SwiGLU)
            cfg = self.moe_config
            self._frost = MoELayer(MoEConfig(
                routing=RoutingConfig(num_experts=cfg.num_local_experts, top_k=self.frost_topk),
                quant=QuantConfig(),
                experts=ExpertConfig(intermediate_size=cfg.intermediate_size_per_partition,
                                     local_num_experts=cfg.num_local_experts,
                                     local_expert_offset=0, num_fused_shared_experts=0),
                activation=SwiGLU(),
                backend=BackendOptions(candidates=(FrostLowLatencyConfig(max_num_tokens=8),)),
            ))
        return self._frost

    def _run_frost(self, x, w1, w2, topk_weights, topk_ids):
        from flashinfer.fused_moe import MoEActivationPack, MoEWeightPack
        pack = MoEWeightPack()
        pack.prepare_for("frost_low_latency", {"w1_weight": w1, "w2_weight": w2})
        act = MoEActivationPack(x, None, topk_ids.to(torch.int32),
                                topk_weights.to(torch.float32))
        return self._frost_layer()(act, pack)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
              global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
              workspace2, expert_tokens_meta, apply_router_weight_on_input):
        if self.max_frost_tokens and is_flashinfer_autotuning():
            for t in range(1, min(self.max_frost_tokens, hidden_states.shape[0]) + 1):
                self._run_frost(hidden_states[:t], w1, w2, topk_weights[:t], topk_ids[:t])
        if hidden_states.shape[0] > self.max_frost_tokens or apply_router_weight_on_input:
            return super().apply(output, hidden_states, w1, w2, topk_weights, topk_ids,
                                 activation, global_num_experts, expert_map, a1q_scale,
                                 a2_scale, workspace13, workspace2, expert_tokens_meta,
                                 apply_router_weight_on_input)
        output.copy_(self._run_frost(hidden_states, w1, w2, topk_weights, topk_ids))
```

Notes on the sketch:
- **Build the weight pack per call from the `w1`/`w2` arguments**, not once at load. Weight reloads (`replace_parameter`) would otherwise leave stale pointers. Building a dict costs only Python time, and Python runs only at capture.
- `self.moe_config` is set by the `FusedMoEExperts` base constructor (read in source). Inherited methods (`workspace_shapes`, `finalize_weight_and_reduce_impl` → no-op, `activation_format` → Standard) are correct for both paths.
- Creating the `MoELayer` lazily means its first construction happens during a profiling or dummy run, which comes before warmup and capture. If construction JIT-compiles kernels (unverified), it adds to startup time; the Modal FlashInfer cache volume already keeps compiled artifacts.
- One `MoELayer` per vLLM layer is the safe choice; FlashInfer recommends one per thread or stream. Sharing one per distinct config is a later optimization.

### 7.4 Threshold policy

```python
def frost_max_tokens(moe) -> int:
    if envs.VLLM_FLASHINFER_FROST_MAX_TOKENS is not None:
        return max(0, min(8, envs.VLLM_FLASHINFER_FROST_MAX_TOKENS))
    i, e = moe.intermediate_size_per_partition, moe.num_experts
    if i <= 1024:
        if e >= 256:
            return 8   # Qwen3.5-35B-A3B (measured)
        if e >= 128:
            return 4   # Qwen3-30B-A3B (measured)
        if e >= 64:
            return 3   # OLMoE-1B-7B (measured)
    if i <= 2048:
        return 2       # DeepSeek-V3-like (estimated, §2.6)
    return 1           # Mixtral-like (estimated, §2.6)
```

The I ≤ 1024 rows are the run3 cutoffs (§2.9). The rest are still the §2.6 estimates; those shapes don't fit on one H100, and TP/EP isn't supported. The backend logs the chosen value once per model (`logger.info_once`).

**Why the cutoff depends on E (interpretation):** Frost reads weights once per route, so it loses ground once tokens start sharing experts. With uniform top-8 routing, OLMoE at T4 already has about 17% shared routes (32 routes over 64 experts), while Qwen3.5 at T8 has about 10% (64 routes over 256). Sharing is not the whole story: Qwen3 loses at T6 with about 14% shared. Real routing is more concentrated than uniform, so the true cutoff may be lower. The end-to-end run should check that.

**Interaction with CUDA-graph padding:** decode graphs are captured at 1, 2, 4, 8, 16, … (§7.5), so in graph mode a cutoff of 3 behaves like 2 (a batch of 3 runs as 4, on CUTLASS). For OLMoE, setting `VLLM_FLASHINFER_FROST_MAX_TOKENS=4` would keep batches of 3–4 on Frost, where it led in every group but by under 5%.

### 7.5 What happens at each batch size

- **Decode at T ≤ N**: Frost, plus the output copy.
- **Decode at T > N**: CUTLASS, writing directly into `output`.
- **Prefill**: CUTLASS. **This is a behavior change from today's default (CuTeDSL)**: 5–29% slower expert time at 1,024–8,192 tokens (measured, §2.9). Its end-to-end size must still be measured (§9.3).
- **Padded graph sizes**: vLLM pads decode batches up to a capture size. At the pin the default sizes are `[1, 2, 4] + range(8, 256, 8) + range(256, max + 1, 16)` (read in source, `vllm/config/vllm.py`). The threshold compares against the padded T. Padded rows run real routes, which is harmless.

### 7.6 Autotuning hook

**Problem (read in source):** `kernel_warmup.flashinfer_autotune` runs one dummy forward at `max_num_batched_tokens` (and deferred-finalize sizes) inside `fi_utils.autotune(tuning_buckets=..., round_up=True)`. Frost is only called for T ≤ N, so it is never tuned. Its `MoELayer` would then cache the default tactic `("ffma", 1)` at capture.

**Fix:** when `is_flashinfer_autotuning()` is true, `apply` also runs Frost on prefixes of the dummy batch, T = 1 … N (the loop at the top of `apply` in §7.3). This happens inside FlashInfer's tuning context, so `AutoTuner.choose_one` profiles Frost's tactics for each exact T and caches them. Each layer's `MoELayer._winners` fills on its first call. Tune every T from 1 to N, not only powers of two, because odd T can occur in eager mode.

**Verify on the GPU (unverified):**
- After warmup, `layer._frost._winners` should hold 3-tuple tactics such as `('ffma', 8, 1)` for qwen3 at T4, matching §4's table, rather than `('ffma', 1)`.
- `round_up=True` and the bucket list must not change Frost's cache keys.

If either check fails, add an explicit Frost warmup function (for example in `vllm/model_executor/warmup/`) that runs `with autotune(True):` over T = 1 … N for each Frost layer before capture.

### 7.7 Support matrix for Friday

| Dimension | Supported | Otherwise |
|---|---|---|
| GPU | SM90 (H100/H200) | Not selectable |
| dtype | BF16 activations and weights | Rejected (FP16 is possible later: Frost has `prepare_fp16_weights`) |
| Activation | SwiGLU (`SILU`) without clamp/alpha/beta | Rejected |
| Bias | None | Rejected |
| Parallelism | TP = 1, no EP, no DP all2all | Rejected (TP/EP is follow-up work) |
| Geometry | H % 128 == 0, I % 128 == 0, top-k ≤ 32 | Rejected |
| LoRA | Not supported (CUTLASS `moe_sum` raises) | The LoRA path returns before the oracle loop |

### 7.8 Tests

All tests skip unless the device is SM90 and `has_flashinfer_frost_moe()` is true. None can run on a Mac, so all run on Modal.

1. **Correctness vs reference.** Use small synthetic shapes with the real geometry (for example E = 64, k = 8, H = 2048, I = 1024, and E = 128, k = 8, H = 2048, I = 768). T ∈ {1, 2, 3, 4, 5, 8, 16, 64, 512}. Compare with a float32 PyTorch reference (copy the reference pattern from the CuTeDSL test). Require relative L2 ≤ 0.01; Frost measured 0.0038.
2. **Both branches run.** Spy on `_run_frost` and `FlashInferExperts.apply` to assert that T ≤ N goes to Frost and T > N to CUTLASS. Also assert that `VLLM_FLASHINFER_FROST_MAX_TOKENS=0` routes everything to CUTLASS.
3. **Determinism.** 20 repeated calls at each T ≤ N give bitwise-identical output.
4. **CUDA graphs.** Capture at T ∈ {1, 2, 4}, then replay with new inputs and a poisoned output buffer (Srikar's pattern in `vllm_main_integration/upstream_candidate/test_small_align.py`). The replay must match eager output.
5. **Selection.** `moe_backend="flashinfer_frost"` picks `FlashInferFrostExperts` on SM90. Configs with a bias, EP, `I % 128 != 0` or a non-SiLU activation are rejected with the stated reason.
6. **Autotune hook.** Under `autotune(True)` with T = 64, Frost runs for T = 1 … N, and afterwards `_winners` has N entries.

---

## 8. Pitfalls checklist

1. **Layout mismatch**: forgetting the gate/up swap gives plausible-looking but wrong outputs. Test 1 catches it.
2. **The intermediate-size padding trap**: if I % 128 ≠ 0 (for example after a TP split, 768/4 = 192), Frost expects padded tensors CUTLASS doesn't have. The support check must reject these.
3. **dtypes**: `topk_ids` must be `int32` and `topk_weights` `float32`. vLLM's routers produce varying dtypes, so always cast (the casts are captured in the graph; they're tiny).
4. **Untuned Frost**: see §7.6. Silent and only a performance issue, but it would erase much of the gain.
5. **Cross-backend timing during capture**: never put more than one candidate in the Frost `MoELayer`; that is design B and needs its own warmup handling.
6. **The output copy**: leave it in for Friday and report it (3.5–5% at T1).
7. **Prefill regression**: CUTLASS replaces CuTeDSL for large T. Measure time to first token, not just inter-token latency.
8. **Defaults**: do not touch `_get_priority_backends`. The backend is opt-in through `--moe-backend flashinfer_frost`.
9. **Version drift**: Frost's backend directory matches between 0.7.6.post1 and 0.7.8rc3, but the `MoELayer` and autotuner code around it may differ. Run everything on the pinned 0.7.6.post1 that vLLM installs. Run2 used 0.7.8rc3.
10. **Commit hygiene**: no co-author or tool trailers in commits (project rule).

---

## 9. Validation plan

### 9.1 Correctness (GPU, about 15 minutes)

Run the tests from §7.8 on one H100 using the Modal `vllm_image`: the official pinned wheel with FlashInfer 0.7.6.post1, plus the overlay from §10.

### 9.2 Same-card layer benchmark (first GPU task, about 25 minutes)

This uses the existing harness in [`h100_profiling/`](../h100_profiling/) with Srikar's protocol, on the **vLLM image (FlashInfer 0.7.6.post1)**, all arms on the same card:

- **Arms:** CuTeDSL (today's default), CUTLASS, Frost (the harness's `frost_arm`), and the new `flashinfer_frost` backend through `vllm_layer(shape, "FLASHINFER_FROST", ...)`. Once the enum exists, the harness's oracle patch picks it up with no other change.
- **Shapes:** olmoe, qwen3, qwen35 (plus dsv3 and mixtral if time allows).
- **Decode sizes:** T ∈ {1, 2, 3, 4, 5, 6, 8, 16, 32}.
- **Prefill sizes:** T ∈ {256, 1024, 4096, 8192}, CuTeDSL vs CUTLASS vs Triton only. The harness may need a small change for large T, since it was built for decode sizes.

**Done as run3 (§2.9)** on one H100, finishing inside its 32-minute work budget. It measured the raw arms. The `flashinfer_frost` backend itself is timed end to end in §9.3 instead.

**Decision gate after 9.2:**
- ~~Replace the §7.4 policy with the measured Frost/CUTLASS crossover for each shape.~~ Done.
- If CUTLASS is no more than about 2% slower than CuTeDSL at prefill sizes, keep design A as is. **It is clearly slower (5–29%)**, so one of these must be picked and the trade-off documented:
  1. Keep design A and report decode gains next to the time-to-first-token cost.
  2. Use Triton as the fallback, with a swapped-halves activation (Triton computes `[up | gate]` with these weights, so call `silu(second half) * first half`). This costs one extra small copy per call and touches vLLM's Triton experts. **Run3 shows it is deterministic but no faster at prefill than CUTLASS** (slower at 4,096+ tokens on OLMoE and Qwen3), so it only buys determinism.
  3. Use CuTeDSL for prefill with a second weight copy, for OLMoE only.

### 9.3 End-to-end latency (about 25 minutes for OLMoE, 50 for Qwen3-30B-A3B including accuracy)

- **Comparison:** default (`auto`, which is CuTeDSL) vs `--moe-backend flashinfer_frost`. Same container, same card, interleaved repetitions.
- **Decode:** `vllm bench latency` with batch sizes 1, 2, 4 and 8, about 512 input tokens and 256 output tokens, at least 3 repetitions each. Check the flag names with `--help` at the pin.
- **Prefill:** time to first token for 1 × 2,048 and 8 × 1,024 prompts (`vllm bench serve` with a fixed request rate, or offline `LLM.generate` timing).
- **Record:** vLLM's log line naming the backend, the chosen `max_frost_tokens`, graph capture sizes, and GPU UUID.
- **Expected size** (estimate): expert-time savings of about 6.7 µs × 16 layers ≈ 0.11 ms per step for OLMoE, and about 5.9 µs × 48 ≈ 0.28 ms per step for Qwen3-30B-A3B at batch 1 (from §2.2, cold-L2 expert-block times). Divide by the measured step time to get the percent change.

### 9.4 Accuracy

- **Greedy agreement:** the same 64–128 prompts, greedy, both backends. Report the share of identical output tokens and where they first diverge. Small divergence is expected, since the kernels round differently.
- **Task score:** a GSM8K subset (for example 250 problems) through `lm_eval` with the vLLM model type, both backends. Scores should agree within run-to-run noise.

### 9.5 Proposed acceptance criteria for Friday

1. All tests in §7.8 pass on H100.
2. At the layer level, the new backend is faster than CuTeDSL at T ≤ N for OLMoE and Qwen3 shapes, consistent with §2.3, and **no slower than CuTeDSL by more than about 2%** for T > N at decode sizes.
3. End to end: inter-token latency at batch 1–2 improves, with the size reported with uncertainty; time to first token is reported either way.
4. GSM8K subset and greedy agreement show no accuracy loss beyond noise.

---

## 10. Development and run workflow

- **Code location:** a vLLM checkout at the pin on a new branch (for example `phasemoe/frost-349acd6`). Export the change as a patch into this repo (proposed directory: `frost_integration/`, with `patches/`, the tests, run scripts and results, mirroring `vllm_main_integration/`).
- **No vLLM build:** the change is Python-only. Srikar's [`vllm_main_integration/environment/overlay.py`](../vllm_main_integration/environment/overlay.py) builds a symlink overlay of the exact installed wheel with the branch's changed `.py` files on top; run with `PYTHONPATH=<overlay>`. Our Modal `vllm_image` ([`h100_profiling/modal_app.py`](../h100_profiling/modal_app.py)) already installs the official pinned wheel with FlashInfer 0.7.6.post1.
- **Model weights:** download OLMoE-1B-7B and Qwen3-30B-A3B into a Modal volume using a **CPU-only** function, so no H100 time is spent waiting on downloads.
- **Debug order:** test-level work first, then OLMoE end-to-end (loads in seconds), then Qwen3-30B-A3B once at the end.

**GPU budget (estimate):**

| Job | Time | Cost at $4.29/h |
|---|---|---|
| Correctness tests (§9.1) | about 15 min | about $1.10 |
| Same-card layer benchmark incl. prefill sizes (§9.2) | about 25 min | about $1.80 |
| OLMoE end-to-end (§9.3) | about 25 min | about $1.80 |
| Qwen3-30B-A3B end-to-end and accuracy (§9.3, §9.4) | about 50 min | about $3.60 |
| **Planned subtotal** | **about 2 h** | **about $8.60** |
| Debugging margin (each failed attempt costs 3–8 min of startup) | up to 2 h | up to $8.60 |

Confirm each job's configuration and estimated cost before launching (project rule).

---

## 11. Schedule to Friday

| Day | Work | Exit condition |
|---|---|---|
| **Tue Dec 15** | vLLM branch at the pin; backend name, oracle, experts class, env var and tests written; overlay builds; static checks pass | Code complete, untested on GPU |
| **Wed Dec 16** | GPU: correctness (§9.1), then same-card layer benchmark incl. prefill (§9.2); set the thresholds from data | Tests green; crossover table measured; the §9.2 decision made |
| **Thu Dec 17** | GPU: OLMoE end-to-end, then Qwen3-30B-A3B end-to-end and accuracy (§9.3, §9.4) | End-to-end numbers with uncertainty |
| **Fri Dec 18** | Write-up and figures, patch committed, reproduction commands; optional upstream draft PR | Deliverable |

---

## 12. What is verified and what is not

| Claim | Status |
|---|---|
| Frost layout `[up; gate]`, I padded to 128; constraints H % 128, I % 32 | Read in source (FlashInfer 0.7.8rc3 `prepare.py`; backend identical in 0.7.6.post1) |
| vLLM `FLASHINFER_CUTLASS` converts to `[up; gate]` with `swap_w13_to_w31` | Read in source (vLLM pin) |
| FlashInfer `CutlassBf16Config` takes canonical `[up, gate]` with no reordering | Read in source (0.7.6.post1) |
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
| End-to-end gain and break-even for design A (§2.9, §9.3) | **Estimated** from layer times; design A was not pursued |
| Frost + CuTeDSL end to end: decode 1.056× faster per token at OLMoE batch 1, 1.070× and 1.069× at Qwen3 batches 1 and 2; parity above the cutoff and at prefill; identical KV cache; GSM8K 96.0% vs 96.8% | Measured (e2e1, one H100, five pairs from three deployments per arm); OLMoE's bootstrap interval reaches 0.992 |
| FlashInfer's managed autotune cache skips CuTe-DSL compilation on a hit, so tactics compile during inference | Measured in the e2e smoke run; that production restarts hit it too is inferred |
| OLMoE's greedy outputs differ across deployments in both arms | Measured (e2e1); per-deployment tactic tuning as the cause is inferred |
| One Qwen3 greedy divergence with a 3-nat swing (§2.13) | Measured; cause **unverified** |
| Model memory figures (§1) | **Estimated** from configs |
| Backend selection and policy tests | Passed on Modal CPU |
| Frost tuning inside vLLM's autotune context keys correctly | Partly: hybrid1 confirms Frost runs at every size up to the cutoff under `autotune(True)`; the cached tactic keys are **unverified** |
| vLLM default capture sizes at the pin | Read in source (`vllm/config/vllm.py`) |
| `vllm bench` flag names at the pin; `lm_eval` pass-through of `moe_backend` | **Unverified** |
| Whether `MoELayer` construction JIT-compiles (startup time) | Partly: Frost adds 9–12 s to vLLM startup (e2e1); how much of that is compilation is **unverified** |
| Behavior under TP > 1 or EP | Not supported, deliberately |

---

## 13. After Friday: research directions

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
- Harness: [`h100_profiling/arms.py`](../h100_profiling/arms.py) (`frost_arm`, `vllm_layer`, `canonical_w13`), [`run.py`](../h100_profiling/run.py), [`timing.py`](../h100_profiling/timing.py), [`trace.py`](../h100_profiling/trace.py), [`modal_app.py`](../h100_profiling/modal_app.py)
- Earlier feasibility review: [`reports/h100-moe-gemm-feasibility.md`](h100-moe-gemm-feasibility.md)
- PhaseMoE on pinned vLLM main (protocol, overlay, test patterns): [`vllm_main_integration/`](../vllm_main_integration/)

**vLLM `349acd674cd14ca3e41774ebf9e6b134bb35bd07`**
- `vllm/model_executor/layers/fused_moe/oracle/unquantized.py`: backend enum, priority list, mapping, weight conversion
- `vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py`: `_setup_kernel`, `process_weights_after_loading`, `apply`
- `vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py`: `FlashInferExperts`, the parent class
- `vllm/model_executor/layers/fused_moe/experts/flashinfer_cutedsl_sm90_moe.py`: the style template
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
- `prepare.py`: `prepare_cutlass_bf16_weights`
