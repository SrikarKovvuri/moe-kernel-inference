# End-to-end: qwen35

Status: complete

| cell | metric | stock | frost | ratio | range | 95% CI | pairs | deployment spread |
|---|---|---|---|---|---|---|---|---|
| decode c1 | itl_p50_ms | 3.737 | 3.501 | 1.066 | 1.060–1.076 | 1.060–1.076 | 5 | 1.6% |
| decode c1 | tpot_p50_ms | 3.736 | 3.500 | 1.066 | 1.059–1.075 | 1.059–1.075 | 5 | 1.6% |
| decode c1 | ttft_p50_ms | 70.896 | 70.568 | 1.006 | 0.962–1.028 | 0.962–1.028 | 5 | 2.4% |
| decode c1 | e2e_p50_ms | 1023.673 | 964.457 | 1.061 | 1.056–1.067 | 1.056–1.067 | 5 | 1.4% |
| decode c1 | tok_s | 250.024 | 265.079 | 1.060 | 1.056–1.067 | 1.056–1.067 | 5 | 1.5% |
| decode c2 | itl_p50_ms | 4.475 | 4.138 | 1.076 | 1.062–1.086 | 1.062–1.086 | 5 | 1.6% |
| decode c2 | tpot_p50_ms | 4.477 | 4.136 | 1.078 | 1.063–1.084 | 1.063–1.084 | 5 | 1.6% |
| decode c2 | ttft_p50_ms | 145.298 | 142.935 | 1.012 | 1.003–1.039 | 1.003–1.039 | 5 | 2.7% |
| decode c2 | e2e_p50_ms | 1287.753 | 1199.289 | 1.071 | 1.057–1.078 | 1.057–1.078 | 5 | 1.5% |
| decode c2 | tok_s | 397.863 | 426.839 | 1.065 | 1.057–1.076 | 1.057–1.076 | 5 | 1.7% |
| decode c4 | itl_p50_ms | 5.945 | 5.946 | 1.000 | 0.997–1.000 | 0.997–1.000 | 5 | 0.5% |
| decode c4 | tpot_p50_ms | 5.920 | 5.922 | 1.000 | 0.998–1.001 | 0.998–1.001 | 5 | 0.5% |
| decode c4 | ttft_p50_ms | 149.408 | 148.023 | 1.004 | 0.963–1.053 | 0.963–1.053 | 5 | 3.4% |
| decode c4 | e2e_p50_ms | 1664.001 | 1659.676 | 1.002 | 0.995–1.006 | 0.995–1.006 | 5 | 0.6% |
| decode c4 | tok_s | 615.624 | 617.780 | 1.001 | 0.995–1.005 | 0.995–1.005 | 5 | 0.7% |
| decode c8 | itl_p50_ms | 8.401 | 8.414 | 0.999 | 0.997–1.000 | 0.997–1.000 | 5 | 0.8% |
| decode c8 | tpot_p50_ms | 8.331 | 8.337 | 0.999 | 0.996–1.001 | 0.996–1.001 | 5 | 1.3% |
| decode c8 | ttft_p50_ms | 156.402 | 152.555 | 1.016 | 0.904–1.533 | 0.904–1.533 | 5 | 56.7% |
| decode c8 | e2e_p50_ms | 2283.681 | 2278.867 | 1.002 | 0.994–1.031 | 0.994–1.031 | 5 | 2.8% |
| decode c8 | tok_s | 895.230 | 897.184 | 1.002 | 0.994–1.032 | 0.994–1.032 | 5 | 2.8% |
| long c2 | itl_p50_ms | 4.472 | 4.128 | 1.074 | 1.068–1.090 | 1.068–1.090 | 5 | 1.7% |
| long c2 | tpot_p50_ms | 4.455 | 4.109 | 1.074 | 1.066–1.088 | 1.066–1.088 | 5 | 1.4% |
| long c2 | ttft_p50_ms | 144.103 | 147.882 | 0.984 | 0.931–1.103 | 0.931–1.103 | 5 | 5.4% |
| long c2 | e2e_p50_ms | 709.345 | 670.321 | 1.058 | 1.046–1.092 | 1.046–1.092 | 5 | 1.6% |
| long c2 | tok_s | 360.715 | 380.476 | 1.055 | 1.037–1.087 | 1.037–1.087 | 5 | 1.2% |
| long c8 | itl_p50_ms | 7.790 | 7.799 | 0.994 | 0.979–1.002 | 0.979–1.002 | 5 | 2.7% |
| long c8 | tpot_p50_ms | 7.934 | 7.954 | 0.999 | 0.946–1.003 | 0.946–1.003 | 5 | 5.9% |
| long c8 | ttft_p50_ms | 256.268 | 257.486 | 0.990 | 0.926–1.120 | 0.926–1.120 | 5 | 13.4% |
| long c8 | e2e_p50_ms | 1263.756 | 1271.218 | 0.983 | 0.940–1.027 | 0.940–1.027 | 5 | 7.6% |
| long c8 | tok_s | 806.220 | 801.436 | 0.983 | 0.939–1.027 | 0.939–1.027 | 5 | 7.7% |
| prefill2k c1 | ttft_p50_ms | 65.715 | 64.781 | 1.001 | 0.975–1.063 | 0.975–1.063 | 5 | 7.0% |
| prefill2k c1 | ttft_mean_ms | 65.650 | 65.445 | 1.002 | 0.968–1.049 | 0.968–1.049 | 5 | 6.4% |
| prefill2k c1 | req_s | 15.220 | 15.269 | 1.002 | 0.968–1.049 | 0.968–1.049 | 5 | 6.3% |
| prefill1k c8 | ttft_p50_ms | 259.423 | 259.980 | 1.018 | 0.853–1.032 | 0.853–1.032 | 5 | 20.1% |
| prefill1k c8 | ttft_mean_ms | 251.865 | 251.234 | 1.015 | 0.822–1.034 | 0.822–1.034 | 5 | 24.8% |
| prefill1k c8 | req_s | 24.635 | 24.883 | 1.011 | 0.790–1.026 | 0.790–1.026 | 5 | 29.9% |

Greedy agreement: 14 of 32 prompts identical over 128 tokens; median first difference at token 49.5.
Repeats, stock: 21/21 identical in one deployment, 86/86 across deployments, rechecks 16/16.
Repeats, frost: 24/24 identical in one deployment, 83/83 across deployments, rechecks 16/16.
Memory, stock: KV cache [487424] tokens, torch max reserved 64.89 GiB, median startup 146 s.
Memory, frost: KV cache [487424] tokens, torch max reserved 64.89 GiB, median startup 151 s.

Tactics: 3 distinct Frost sets across Frost deployments, 6 distinct CuTe-DSL sets.

| deployment | pinned | Frost tactic by batch | CuTe-DSL set | ITL c1 (ms) | ITL c2 (ms) |
|---|---|---|---|---|---|
| 0_stock | False | — | e0155e75 | 3.737 | 4.475 |
| 1_frost | False | 1: ['ffma', 2, 2]; 2: ['ffma', 1, 1]; 3: ['ffma', 2, 1] | b579413c | 3.523 | 4.138 |
| 2_stock | False | — | 2e5e2ec7 | 3.737 | 4.494 |
| 3_frost | False | 1: ['ffma', 1, 4]; 2: ['ffma', 2, 2]; 3: ['ffma', 1, 1] | 84c2c736 | 3.498 | 4.203 |
| 4_stock | False | — | 276b9cf4 | 3.729 | 4.458 |
| 5_frost | False | 1: ['ffma', 1, 1]; 2: ['ffma', 1, 1]; 3: -1 | 1ee91296 | 3.468 | 4.136 |
Compiled during frost decode c8 rep 0 (1_frost): {'Triton/_fused_gdn_gated_rms_norm_kernel': 1}.
Compiled during stock decode c8 rep 0 (0_stock): {'Triton/_fused_gdn_gated_rms_norm_kernel': 1}.
Compiled during stock decode c8 rep 1 (2_stock): {'Triton/_fused_gdn_gated_rms_norm_kernel': 1}.
Compiled during frost decode c8 rep 2 (3_frost): {'Triton/_fused_gdn_gated_rms_norm_kernel': 1}.
Compiled during stock decode c8 rep 3 (4_stock): {'Triton/_fused_gdn_gated_rms_norm_kernel': 1}.
Compiled during frost decode c8 rep 4 (5_frost): {'Triton/_fused_gdn_gated_rms_norm_kernel': 1}.

GPU, 0_stock: SM clock median 1980.0 MHz (min 1980.0), max 44.88 °C, mean power 401 W, limit reasons none.
GPU, 1_frost: SM clock median 1980.0 MHz (min 1980.0), max 45.53 °C, mean power 413 W, limit reasons none.
GPU, 2_stock: SM clock median 1980.0 MHz (min 1980.0), max 46.5 °C, mean power 402 W, limit reasons none.
GPU, 3_frost: SM clock median 1980.0 MHz (min 1980.0), max 46.59 °C, mean power 408 W, limit reasons none.
GPU, 4_stock: SM clock median 1980.0 MHz (min 1980.0), max 47.09 °C, mean power 406 W, limit reasons none.
GPU, 5_frost: SM clock median 1980.0 MHz (min 1980.0), max 42.28 °C, mean power 408 W, limit reasons none.

Verdict: backend_and_graphs=True, decode_faster_at_cutoff=True, no_median_below_parity=True, reproducible_within_deployment=True, kv_cache_kept=True, no_moe_jit_during_inference=True
