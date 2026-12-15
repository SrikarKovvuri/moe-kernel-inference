# Does bucketing a mixed MoE batch help on the RTX 4060 Laptop?

| Workload | Active experts | Buckets / launches A,B,C | A time (µs) | B time (µs) | C time (µs) | A/C speedup | Trial range |
|---|---:|---:|---:|---:|---:|---:|---:|
| Requested mix | 30 | 4 / 1,4,4 | 611.8 | 646.0 | 651.1 | 0.957× | 0.936–0.969 |
| Wider mix | 42 | 6 / 1,6,6 | 858.5 | 902.4 | 884.7 | 0.970× | 0.959–0.989 |
| Homogeneous control | 32 | 1 / 1,1,1 | 648.0 | 640.5 | 643.8 | 0.998× | 0.995–1.006 |
| technical | 60 | 23 / 1,23,23 | 1,160.7 | 1,333.3 | 1,428.7 | 0.812× | 0.798–0.913 |
| narrative | 64 | 22 / 1,22,22 | 1,207.5 | 1,344.8 | 1,340.8 | 0.901× | 0.792–0.903 |
| structured | 62 | 23 / 1,23,23 | 1,157.7 | 1,277.8 | 1,282.3 | 0.903× | 0.823–0.912 |
| WikiText 4 | 60 | 28 / 1,28,28 | 1,162.7 | 1,613.8 | 1,671.2 | 0.696× | 0.596–0.880 |
| WikiText 2184 | 64 | 31 / 1,31,31 | 1,208.7 | 1,674.9 | 1,625.8 | 0.743× | 0.609–0.867 |
| WikiText 4357 | 62 | 32 / 1,32,32 | 1,146.7 | 1,369.8 | 1,362.3 | 0.838× | 0.825–0.842 |

Synchronized wall time per complete batch. Each latency is the median of three trial medians. A/C is the median of the three within-trial ratios, followed by their full range. Each technical, narrative, structured and WikiText row replays a **first-layer prefill** route. Their weights and activations are synthetic.

A uses one tuned grouped GEMM. B splits the same logical row tiles across exact-count buckets using A’s tile. C uses B’s bucket order and selects a tile for each (tokens per expert, experts in bucket) pair.

## Where the time went

| Workload | GPU A / B / C (µs) | GPU A/C (trial range) | Split cost B−A (µs) | Recovered B−C (µs) | Net A−C (µs) | B=C configs |
|---|---:|---:|---:|---:|---:|---:|
| Requested mix | 530.9 / 564.7 / 568.3 | 0.956× (0.934–0.963) | +22.2 | -1.6 | -28.0 | 1/4 |
| Wider mix | 750.1 / 780.8 / 786.9 | 0.958× (0.953–0.964) | +31.3 | +17.3 | -26.2 | 0/6 |
| Homogeneous control | 576.5 / 570.9 / 579.6 | 0.995× (0.991–1.002) | +2.4 | -1.1 | -1.5 | 1/1 |
| technical | 1,075.2 / 1,281.5 / 1,309.2 | 0.815× (0.781–0.904) | +172.6 | -81.1 | -267.9 | 0/23 |
| narrative | 1,135.6 / 1,274.4 / 1,263.1 | 0.903× (0.774–0.905) | +148.3 | +23.3 | -133.3 | 0/22 |
| structured | 1,113.1 / 1,226.2 / 1,218.0 | 0.914× (0.853–0.915) | +120.1 | -4.5 | -124.7 | 0/23 |
| WikiText 4 | 1,096.7 / 1,615.9 / 1,656.8 | 0.662× (0.580–0.884) | +451.0 | -38.6 | -508.5 | 0/28 |
| WikiText 2184 | 1,144.8 / 1,637.4 / 1,550.3 | 0.749× (0.590–0.869) | +466.2 | +0.5 | -417.1 | 2/31 |
| WikiText 4357 | 1,110.0 / 1,328.1 / 1,321.5 | 0.840× (0.826–0.846) | +223.1 | +2.0 | -217.5 | 0/32 |

GPU columns use elapsed CUDA events enclosing every launch. Differences in microseconds use within-trial wall medians. Positive split cost means B took longer. Positive recovery means C bought back time. Positive net means C finished sooner than A. Each difference is summarized independently. [Per-trial timings, ratios and margins](trials.csv) · [Every selected tile, warp count and expert list](configurations.csv).

The homogeneous control was the only workload where B and C chose identical configurations for every bucket.
The homogeneous control reused the same callable and schedule pointer for all arms. Its A/B ranges were 0.996–1.012× on the wall clock and 0.993–1.018× on the GPU clock.

## Measurement conditions

All arms call the existing general Triton grouped dot with BF16 [M,1024] × [1024,2048] operands, FP32 accumulation and the same BF16 output buffer. Stable expert packing is shared. Each schedule contains (expert, packed start, packed stop) descriptors. Concatenating B’s schedules exactly reproduces A’s schedule. Every synthetic token selects eight distinct experts. [Full count histograms, expert counts and trace provenance](workloads.json).

The requested mix copied **zero activation, weight or output bytes for bucketing**. Its schedule sizes were 360/360/360 bytes for A/B/C. Rebuilding and uploading those descriptors separately took 188.9/474.5/517.9 µs wall. The main comparison supplies prepared descriptors to all arms. The profiler counted every expected grouped launch on a single stream and observed zero device copies or memsets inside the calls.

A and C both tested the same 12 configurations on training seeds 101 and 202. A was tuned on each whole workload. C was timed in full bucket sweeps at the actual expert counts. The 119 distinct (M,E) choices and nine A choices were frozen before evaluation. Seeds 0/11/22 use identical routes across trials, fresh activations, 25 warmups and 120 randomized paired A/B/C rounds per workload and seed. An independent FP32 reference checks original token/slot order. All A/B outputs matched bit for bit. [Frozen choices](../frozen.json) · [Training](../raw/training.json) · [Raw evaluation and profiler evidence](../raw/evaluation.json).

Local RTX 4060 Laptop under WSL, PyTorch 2.9.0+cu128, Triton 3.5.0. Across 27 evaluation telemetry samples, SM clocks ranged 450–2625 MHz (median 2610), power 5.1–44.8 W (median 40.0), temperature 38.0–49.6 °C. These whole-run readings also cover setup and checks. [Clock and power samples](../raw/evaluation.telemetry.csv) · [Reproduction commands](../README.md).

## Decision

**One tuned grouped launch beat C on all 8 mixed workloads, in all 24 workload/trial comparisons, on both clocks.** Even with bucket construction free, none left a positive time budget for a runtime bucket builder.

On the wider 32-token batch, choosing tiles for its six buckets recovered 17.3 µs per batch relative to B. C still took 26.2 µs longer than A by the median within-trial wall difference.
