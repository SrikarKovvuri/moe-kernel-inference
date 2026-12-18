# H100 expert-block profiling against vLLM's backends

**Switching vLLM's Hopper BF16 MoE backend from CuTeDSL to FlashInfer's Colonels kernel recovers 12–15% of the routed MoE block at one and two tokens on the small-expert models (OLMoE, Qwen3-30B-A3B, Qwen3.5-35B-A3B), clearing the 8% gate; a new kernel is not needed to get there.** Colonels runs 1.14–1.20× faster than CuTeDSL on the same card (both on FlashInfer 0.7.8rc3) for those shapes, and 1.03–1.09× on Mixtral and DeepSeek-V3. Beyond Colonels, the measured read floor leaves 10–17% of the block at one token on the small-expert shapes, so a kernel study remains justified there, but not for large experts, where every backend is within 1–5% of the floor. Tuned Triton tiles and a separate FC2 tile gain at most 1.3% over shipped Triton, and BF16 swap-AB ranges from 2% faster to 6% slower. Colonels accumulates atomically, so adopting it trades away the bitwise reproducibility vLLM chose for CuTeDSL.

**Follow-up ([run 2](results/run2/README.md)):** Colonels' lead replicates on six more H100s. FlashInfer's deterministic Frost backend matches it at one token (within 1%) and stays within 0–5% at two, with CuTeDSL-level accuracy. It already ships in the FlashInfer version vLLM pins. Run 2 recommends integrating Frost first.

## What ran

Everything ran on Modal H100 80GB HBM3 (SXM5, 132 SMs) on 14 December 2026, one container per job, ten H100 jobs in parallel. Two images were used:

| Image | Stack | Backends |
| --- | --- | --- |
| Pinned | vLLM `349acd67`, FlashInfer 0.7.6.post1, PyTorch 2.14.0+cu132, Triton 3.8.0, CUDA 13.2 (Phase 2's container) | CuTeDSL (vLLM default), CuTeDSL with fused atomic finalize, FlashInfer CUTLASS, Triton shipped, Triton tuned, Triton tuned with separate FC2 tile, Triton BF16 swap-AB, Triton FP8 W8A8 |
| FlashInfer 0.7.8rc3 | Pinned plus `flashinfer-python==0.7.8rc3` | Colonels (unified API, autotuned), CuTeDSL through vLLM's unchanged adapter, Triton shipped as anchor |

Shapes (routed experts only, BF16 SwiGLU, random weights):

| Shape | Experts × width | Hidden | Top-k |
| --- | --- | --- | --- |
| OLMoE-1B-7B | 64 × 1024 | 2048 | 8 |
| Qwen3-30B-A3B | 128 × 768 | 2048 | 8 |
| Qwen3.5-35B-A3B | 256 × 512 | 2048 | 8 |
| Mixtral 8×7B | 8 × 14336 | 4096 | 2 |
| DeepSeek-V3 layer | 256 × 2048 | 7168 | 8 |

Each vLLM backend is built through `FusedMoEFactory` with the backend oracle restricted to one choice and called as `UnquantizedFusedMoEMethod.forward_native` calls it, with precomputed routing. Each cell (shape × 1, 2, 4, 8 tokens) follows Srikar's paired protocol: CUDA-graph replay, five held-out routing groups of 50 shuffled rounds, GPU events and synchronized wall time, with a 256 MB read-only L2 flush before every sample. Triton tiles are chosen on a separate development input (54 FC1 tiles, then 54 FC2 tiles at the winning block height). Every backend's output is compared with an FP32 reference; all 220 timed backend-cells passed (relative L2 error 0.003–0.019 for BF16, 0.06–0.07 for FP8). The router (gate GEMM plus `fused_topk`) is timed once per cell and is identical across backends.

Supporting measurements on separate H100s: a read-bandwidth ceiling per card (25–800 MB, best of 12 launch geometries), Nsight Systems timelines with graph nodes traced, and Nsight Compute `--set full` with cache flushing on CuTeDSL and Triton at one and two tokens.

## Results

Expert block in µs, median of group medians, cold L2. "Default" is vLLM's pinned CuTeDSL. "Best BF16" excludes FP8. Colonels and FlashInfer-0.7.8rc3 numbers are rescaled to the pinned card through the shared Triton anchor; the last column is the unscaled same-card ratio of CuTeDSL to Colonels.

| Shape | T | Router | Default | Best BF16 | Best µs | FP8 | Floor | Gain from switching | Headroom over best | Colonels speedup, same card |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMoE | 1 | 12.8 | 53.0 | Colonels | 45.3 | 46.8 | 38.7 | **11.6%** | **11.5%** | 1.16× |
| OLMoE | 2 | 12.8 | 85.7 | Colonels | 72.3 | 64.6 | 65.7 | **13.7%** | 7.8% | 1.14× |
| OLMoE | 4 | 12.7 | 142.3 | CuTeDSL fused finalize | 137.4 | 108.3 | 116.7 | 3.2% | 13.8% | 1.09× |
| OLMoE | 8 | 12.8 | 208.7 | Colonels | 187.4 | 129.8 | 177.6 | 9.6% | 4.9% | 1.12× |
| Qwen3 | 1 | 12.8 | 41.5 | Colonels | 34.7 | 38.9 | 29.9 | **12.6%** | **10.0%** | 1.16× |
| Qwen3 | 2 | 12.8 | 69.2 | Colonels | 57.5 | 50.8 | 52.9 | **14.3%** | 6.6% | 1.17× |
| Qwen3 | 4 | 12.5 | 116.4 | Colonels | 99.4 | 77.0 | 99.1 | 13.2% | 0.3% | 1.11× |
| Qwen3 | 8 | 12.6 | 188.0 | Triton FC2 tile | 178.5 | 113.3 | 159.9 | 4.7% | 9.7% | 0.93× |
| Qwen3.5 | 1 | 12.5 | 36.1 | Colonels | 28.9 | 37.2 | 22.0 | **14.7%** | **16.7%** | 1.20× |
| Qwen3.5 | 2 | 12.1 | 54.1 | Colonels | 46.1 | 47.6 | 37.2 | **12.1%** | **15.3%** | 1.16× |
| Qwen3.5 | 4 | 12.1 | 88.3 | Colonels | 74.4 | 64.4 | 67.2 | 13.9% | 8.3% | 1.14× |
| Qwen3.5 | 8 | 12.5 | 154.9 | Colonels | 140.2 | 101.4 | 123.4 | 8.8% | 11.0% | 1.09× |
| Mixtral | 1 | 12.3 | 247.4 | Colonels | 231.0 | 148.4 | 226.2 | 6.3% | 2.0% | 1.05× |
| Mixtral | 2 | 11.4 | 371.9 | Colonels | 337.1 | 207.5 | 361.9 | **9.1%** | ≤0 | 1.08× |
| Mixtral | 4 | 11.5 | 712.0 | Triton FC2 tile | 689.0 | 372.2 | 655.9 | 3.2% | 4.7% | 1.04× |
| Mixtral | 8 | 11.4 | 935.6 | Colonels | 892.9 | 487.6 | 882.1 | 4.5% | 1.2% | 1.06× |
| DeepSeek-V3 | 1 | 12.9 | 262.5 | Colonels | 235.8 | 147.2 | 231.0 | **9.7%** | 2.0% | 1.09× |
| DeepSeek-V3 | 2 | 12.9 | 498.3 | Colonels | 466.9 | 260.2 | 450.4 | 6.1% | 3.4% | 1.08× |
| DeepSeek-V3 | 4 | 13.0 | 951.8 | Colonels | 894.4 | 488.3 | 877.7 | 6.0% | 1.8% | 1.07× |
| DeepSeek-V3 | 8 | 12.7 | 1769.5 | Colonels | 1701.9 | 937.9 | 1686.1 | 3.8% | 0.9% | 1.03× |

"Gain from switching" is (default − best) / (router + default). "Headroom over best" is (best − floor) / (router + best), where the floor is the mean number of distinct active experts times 12.6–88 MB per expert, divided by the same card's read ceiling at the nearest buffer size. Mixtral at two tokens lands below this floor after anchor rescaling; Colonels streams at the ceiling there. [Full per-backend timings](results/run1/summary.md) are in the generated summary.

### The read ceiling falls sharply for small transfers

| Buffer | 25 MB | 50 MB | 75 MB | 100 MB | 200 MB | 400 MB | 800 MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB/s, seven cards | 1740–1813 | 2245–2311 | 2485–2534 | 2603–2666 | 2836–2904 | 2977–3044 | 3049–3115 |

One token of Qwen3.5 streams about 50 MB, where even a plain read reaches only about 2.3 TB/s, 69% of the 3.35 TB/s datasheet figure. Large-expert layers stream 700 MB or more and run at the ceiling.

### Where the time goes

Nsight Systems, µs per graph replay at one token (sum of kernel durations can exceed the span because CuTeDSL launches its kernels with programmatic dependent launch, so they overlap):

| Shape | Backend | Kernels | Span | FC1 | FC2 | Other kernels |
| --- | --- | --- | --- | --- | --- | --- |
| OLMoE | CuTeDSL | 4 | 43.8 | 26.0 | 14.2 | 11.7 (overlapped) |
| OLMoE | CuTeDSL fused finalize | 3 | 44.1 | 26.3 | 14.0 | 2.9 |
| OLMoE | Triton shipped | 5 | 44.6 | 25.2 | 14.3 | 5.1 |
| OLMoE | CUTLASS | 5 | 49.8 | 25.0 | 15.0 | 9.7 |
| Qwen3 | CuTeDSL | 4 | 36.1 | 21.4 | 11.4 | 9.7 (overlapped) |
| Qwen3 | Triton shipped | 5 | 37.2 | 20.5 | 11.8 | 4.9 |
| DeepSeek-V3 | CuTeDSL | 4 | 251.3 | 157.3 | 80.7 | 44.2 (overlapped) |
| DeepSeek-V3 | CuTeDSL fused finalize | 3 | 236.5 | 156.8 | 79.4 | 2.1 |

Nsight Compute, one-token GEMMs with caches flushed (boost clocks):

| Shape | Kernel | µs | MB read | TB/s | DRAM % of peak | Tensor pipe % |
| --- | --- | --- | --- | --- | --- | --- |
| OLMoE | Triton FC1 | 28.4 | 67.1 | 2.36 | 74 | 7 |
| OLMoE | Triton FC2 | 16.4 | 33.6 | 2.05 | 64 | 6 |
| OLMoE | CuTeDSL FC1 | 30.4 | 67.1 | 2.21 | 69 | 36 |
| OLMoE | CuTeDSL FC2 | 17.4 | 35.7 | 2.05 | 64 | 32 |
| Qwen3.5 | Triton FC1 | 18.4 | 33.6 | 1.82 | 57 | 6 |
| Qwen3.5 | Triton FC2 | 10.0 | 16.8 | 1.68 | 50 | 5 |
| Qwen3.5 | CuTeDSL FC1 | 17.5 | 33.6 | 1.92 | 60 | 33 |
| Qwen3.5 | CuTeDSL FC2 | 10.8 | 17.9 | 1.66 | 50 | 28 |
| DeepSeek-V3 | Triton FC1 | 162.6 | 469.8 | 2.89 | 87 | 8 |
| DeepSeek-V3 | CuTeDSL FC1 | 161.4 | 469.8 | 2.91 | 87 | 21 |

The HMMA-based Triton kernel and the WGMMA-based CuTeDSL kernel stream weights at the same rate; the tensor pipe is mostly idle in both, and WGMMA's three-to-six-times-higher tensor activity buys nothing in this memory-bound regime. CuTeDSL's separate unpermute kernel costs 5–17 µs of standalone time, mostly hidden by overlap; fusing the finalize with atomics saves 3–4 µs at two tokens on the small shapes (nothing at one token) and 14–16 µs on DeepSeek-V3. vLLM leaves it off for determinism.

## Decision gate

The gate asked whether at least 8% of the MoE block (router plus routed experts) is recoverable at one or two tokens.

- **Cleared by switching backends:** OLMoE, Qwen3 and Qwen3.5 at one and two tokens (12–15%), Mixtral at two tokens and DeepSeek-V3 at one token (9–10%). The kernel already exists in FlashInfer 0.7.8rc3; vLLM at `349acd67` has no Colonels backend and no pull request, issue or code in `vllm-project/vllm` mentions it as of 14 December 2026.
- **Cleared beyond the best existing kernel:** OLMoE, Qwen3 and Qwen3.5 at one token (10–17%) and Qwen3.5 at two tokens (15%). This is the only regime where a new kernel could add something, and the small-buffer ceiling above suggests the remaining gap is mostly the cost of streaming 8–16 separate 4–12 MB experts rather than a GEMM inefficiency.
- **Not cleared:** Mixtral and DeepSeek-V3 against the floor (≤3.4%), and every Triton variant: tuned tiles and separate FC2 tiles stay within 1.3% of shipped Triton and BF16 swap-AB within −2% to +6%, including the four shapes that fall back to vLLM's default config because the pin has an H100 BF16 tuning file only for 256 experts × 512 (Qwen3.5).

Other observations:

- FlashInfer CUTLASS is the slowest BF16 backend at one and two tokens (10–17 µs behind shipped Triton on Qwen3 and Qwen3.5).
- CuTeDSL on FlashInfer 0.7.8rc3 shows no consistent change from the pinned CuTeDSL after anchor rescaling (−5% to +14%, the outlier being OLMoE at four tokens). The 128-wide default-tactic change merged on 14 December (FlashInfer #10634) is not in any release yet and was not tested; vLLM autotunes the tactic anyway.
- FP8 W8A8 Triton halves time on large experts (1.7–1.9×) but is slower than BF16 Colonels at one token on the small shapes, where its extra quantization kernels (nine kernels instead of five) cost as much as the bytes saved.

## Limitations

- Random weights with uniform, distinct expert choices per token. Timing depends only on shapes and how many distinct experts are active; real routers create more overlap at eight tokens.
- Routed experts only. Qwen3.5's shared expert and DeepSeek-V3's grouped sigmoid router are not modeled; the router timed here is softmax top-k for every shape. Real DeepSeek-V3 is served in FP8 across GPUs.
- Each job ran on a different physical H100. Shipped Triton varied by up to 12% between cards on identical inputs during smoke tests, so cross-image numbers rely on the Triton anchor; the same-card Colonels ratio is the more reliable comparison.
- The router (about 12.5 µs) is timed as its own cold graph replay, which includes a fixed graph-launch cost. A shorter router would raise every percentage above.
- Modal's sandbox does not allow locking clocks; all measurements ran at boost clocks.
- Batch 2 of DeepSeek-V3 (CUTLASS and FP8) ran in a separate pass on the same card, anchored by its own Triton run, because all layouts do not fit in 80 GB at once.
- The BF16 TMA Triton variant was dropped: vLLM permits TMA only for FP8 block-quantized weights or Blackwell.

## Reproducing

From the repository root with an authenticated Modal client:

```bash
H100_RUN=smoke1 modal run -m h100_profiling.modal_app --plan h100smoke   # fills the compile caches
H100_RUN=run1 modal run --detach -m h100_profiling.modal_app --plan full
H100_RUN=run1 modal run --detach -m h100_profiling.modal_app --plan trace
modal run -m h100_profiling.modal_probe --export run1                      # full Nsight Compute export
modal volume get h100-moe-profiling-out run1 /tmp/pull
python -m h100_profiling.analyze h100_profiling/results/run1 > h100_profiling/results/run1/summary.md
```

The campaign cost $21.27 metered on Modal, all covered by credits, including two smoke rounds and a DeepSeek-V3 rerun. With warm compile caches each sweep job takes 2–6 minutes; the first run in an image spends 20–30 minutes compiling FlashInfer's JIT modules.
