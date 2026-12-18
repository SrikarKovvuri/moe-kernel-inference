# End-to-end: qwen35

Status: failed

| cell | metric | stock | frost | ratio | range | 95% CI | pairs | deployment spread |
|---|---|---|---|---|---|---|---|---|

Repeats, stock: 0/0 identical in one deployment, 0/0 across deployments, rechecks 0/0.
Repeats, frost: 0/0 identical in one deployment, 0/0 across deployments, rechecks 0/0.
Memory, stock: KV cache [487424] tokens, torch max reserved 64.89 GiB, median startup 272 s.

Tactics: 0 distinct Frost sets across Frost deployments, 1 distinct CuTe-DSL sets.

| deployment | pinned | Frost tactic by batch | CuTe-DSL set | ITL c1 (ms) | ITL c2 (ms) |
|---|---|---|---|---|---|
| 0_stock | False | — | b9350b3d | 3.739 | 4.478 |

GPU, 0_stock: SM clock median 1980.0 MHz (min 1980.0), max 43.91 °C, mean power 389 W, limit reasons none.

Verdict: backend_and_graphs=True, decode_faster_at_cutoff=False, no_median_below_parity=False, reproducible_within_deployment=False, kv_cache_kept=False, no_moe_jit_during_inference=True
