# Qwen3 numerics: e2e1 agree-0 divergence at token 53

## Teacher-forced replay (no CUDA graphs, e2e1 stock tokens)

| variant | argmax | p(7046) | p(678) | log-odds 678 over 7046 |
|---|---|---|---|---|
| cute | 7046 | 0.561 | 0.437 | -0.250 |
| frost | 678 | 0.047 | 0.952 | +3.000 |
| frost_at_split | 678 | 0.222 | 0.775 | +1.250 |
| frost_before_split | 678 | 0.084 | 0.905 | +2.375 |

Prefill MoE identical in both runs: True. First differing MoE output (step, layer): (1, 0).

## Kernels against float64, recorded inputs

| kernel | median | p99 | max |
|---|---|---|---|
| cute | 2.73e-03 | 3.05e-03 | 3.54e-03 |
| frost | 3.08e-03 | 4.02e-03 | 5.06e-03 |
| direct | 3.08e-03 | 4.02e-03 | 5.06e-03 |
| stock | 3.08e-03 | 4.02e-03 | 5.06e-03 |
| stock_tuned | 3.08e-03 | 4.02e-03 | 5.06e-03 |
| triton | 3.83e-03 | 4.76e-03 | 6.27e-03 |

Patch bitwise: {'true': 5088, 'of': 5088, 'missing': 0}; tactics: {'true': 3072, 'of': 3072, 'missing': 0}; wrapper: {'true': 5088, 'of': 5088, 'missing': 0}; re-run reproduces the replay: {'true': 5088, 'of': 5088, 'missing': 0}. Wrapper tactic ["('ffma', 1, 2)"], stock Frost tuned ('ffma', 1, 2). Frost outliers: 0, expert outliers: 0. Errors: none.

## Production graph mode, 32 prompts x 128 tokens

| pair | divergences | max swing | perturbations >=1 / >=3 nats (of n) |
|---|---|---|---|
| stock_frost | 27 | 3.25 | 29 / 2 (2019) |
| stock_triton | 27 | 2.38 | 31 / 1 (1608) |
| frost_triton | 23 | 1.75 | 65 / 3 (2263) |

Arms: stock: {'prompts': 32, 'hook_vs_api': 2.0253355614840984e-06, 'same_as_e2e1': 32, 'e2e1_logprob_max_diff': 0.0}; frost: {'prompts': 32, 'hook_vs_api': 2.212822437286377e-06, 'same_as_e2e1': 32, 'e2e1_logprob_max_diff': 0.0}; triton: {'prompts': 32, 'hook_vs_api': 2.1457672119140625e-06}

Graph mode against the replay: stock: identical=True, max diff 0.0; frost: identical=True, max diff 0.0

Checks: patch_bitwise=True, wrapper_bitwise=True, rerun_reproduces_production=True, no_frost_outliers=True, flip_under_forcing=True, frost_comparable_to_triton=True, triton_has_3_nat_swing=False
