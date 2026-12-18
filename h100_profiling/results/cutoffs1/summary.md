# flashinfer_frost cutoffs: the backend through vLLM against CuTeDSL (one H100)

| criterion | result |
|---|---|
| large_matches_cutedsl | False |
| deterministic | True |
| numerics_pass | True |

## Cutoffs (largest T passing at every T up to it)

| shape | measured | kernel | recommended |
|---|---|---|---|
| olmoe | 2 | 1 | 1 |
| qwen3 | 4 | 2 | 2 |
| qwen35 | 3 | 4 | 3 |

## Decode: backend over CuTeDSL; raw Frost kernel for comparison

min_* are the worst uniform group; real_min the worst real-routing group (either clock); vs_raw is raw-kernel time over backend time.

| shape | tokens | event | min_event | min_wall | real_min | accept | raw_event | raw_accept | vs_raw | vs_raw_lo |
|---|---|---|---|---|---|---|---|---|---|---|
| olmoe | 1 | 1.1667 | 1.151 | 1.1204 | None | True | 1.1737 | True | 0.9952 | 0.982 |
| olmoe | 2 | 1.0909 | 1.0658 | 1.0553 | None | True | 1.0802 | True | 1.0092 | 0.9972 |
| olmoe | 3 | 1.0428 | 0.9619 | 0.965 | None | False | 1.0409 | False | 1.0018 | 0.9998 |
| olmoe | 4 | 1.0172 | 1.0039 | 1.0023 | None | False | 1.0211 | False | 1.0015 | 0.9962 |
| olmoe | 5 | 0.9039 | 0.8464 | 0.8588 | None | False | 0.9013 | False | 1.002 | 0.9933 |
| olmoe | 6 | 0.8212 | 0.8085 | 0.8187 | None | False | 0.8213 | False | 1.001 | 0.9991 |
| olmoe | 7 | 0.8132 | 0.7516 | 0.7635 | None | False | 0.8116 | False | 1.001 | 0.9984 |
| olmoe | 8 | 0.7932 | 0.7511 | 0.7624 | None | False | 0.7945 | False | 1.0028 | 0.997 |
| qwen3 | 1 | 1.1711 | 1.1594 | 1.1234 | None | True | 1.177 | True | 0.9973 | 0.995 |
| qwen3 | 2 | 1.1329 | 1.1247 | 1.1048 | None | True | 1.1308 | True | 1.0019 | 0.9965 |
| qwen3 | 3 | 1.0889 | 1.0639 | 1.0557 | None | True | 1.0916 | True | 0.9988 | 0.9947 |
| qwen3 | 4 | 1.0959 | 1.0672 | 1.0608 | None | True | 1.0904 | True | 1.0048 | 0.996 |
| qwen3 | 5 | 1.0596 | 1.0482 | 1.0459 | None | False | 1.0632 | False | 1.0021 | 0.9961 |
| qwen3 | 6 | 0.9895 | 0.9623 | 0.9662 | None | False | 0.9849 | False | 0.9978 | 0.9973 |
| qwen3 | 7 | 0.9726 | 0.9637 | 0.9665 | None | False | 0.9692 | False | 1.0013 | 0.9979 |
| qwen3 | 8 | 0.939 | 0.8789 | 0.8854 | None | False | 0.9399 | False | 0.9985 | 0.9972 |
| qwen35 | 1 | 1.1902 | 1.1747 | 1.1232 | 1.123 | True | 1.194 | True | 1.0012 | 0.9758 |
| qwen35 | 2 | 1.1822 | 1.1698 | 1.1342 | 1.1352 | True | 1.1795 | True | 0.9989 | 0.9879 |
| qwen35 | 3 | 1.1591 | 1.1392 | 1.1167 | 1.0921 | True | 1.1554 | True | 1.0037 | 0.986 |
| qwen35 | 4 | 1.1382 | 1.1265 | 1.1091 | 0.9617 | False | 1.1418 | True | 0.9985 | 0.996 |
| qwen35 | 5 | 1.1273 | 1.0393 | 1.0356 | 0.9187 | False | 1.1179 | False | 1.0036 | 0.9981 |
| qwen35 | 6 | 1.1163 | 1.035 | 1.0298 | 0.8847 | False | 1.1148 | False | 1.0014 | 0.995 |
| qwen35 | 7 | 1.0977 | 1.0937 | 1.0839 | 0.8289 | False | 1.0978 | True | 0.998 | 0.9957 |
| qwen35 | 8 | 1.0863 | 1.0624 | 1.0584 | 0.7598 | False | 1.0794 | True | 1.0028 | 1.0 |

## Large batches: backend against CuTeDSL (base/arm per group)

| shape | tokens | event | wall | lo | hi | within |
|---|---|---|---|---|---|---|
| olmoe | 16 | 0.9992 | 0.9999 | 0.9979 | 1.0023 | True |
| olmoe | 128 | 0.9995 | 0.9999 | 0.9986 | 1.0009 | True |
| olmoe | 1024 | 1.0028 | 1.0026 | 0.9989 | 1.0053 | True |
| olmoe | 8192 | 1.0004 | 1.0003 | 0.9995 | 1.0238 | False |
| qwen3 | 16 | 1.0009 | 1.0005 | 0.9992 | 1.0017 | True |
| qwen3 | 128 | 1.0005 | 1.0001 | 0.9992 | 1.001 | True |
| qwen3 | 1024 | 1.0 | 0.9998 | 0.9991 | 1.0011 | True |
| qwen3 | 8192 | 0.9997 | 0.9996 | 0.9985 | 1.0021 | True |
| qwen35 | 16 | 1.001 | 1.0011 | 0.9998 | 1.0024 | True |
| qwen35 | 128 | 0.9998 | 0.9993 | 0.9988 | 1.0024 | True |
| qwen35 | 1024 | 1.0005 | 1.0005 | 0.9998 | 1.0011 | True |
| qwen35 | 8192 | 1.0007 | 1.0002 | 0.9978 | 1.0091 | True |

## Median latency (us, CUDA-graph replay, cold L2)

| shape | tokens | cutedsl | flashinfer_frost | frost_il |
|---|---|---|---|---|
| olmoe | 1 | 50.61 | 43.49 | 43.28 |
| olmoe | 2 | 81.44 | 73.65 | 74.42 |
| olmoe | 3 | 110.4 | 105.87 | 106.06 |
| olmoe | 4 | 140.11 | 137.74 | 137.23 |
| olmoe | 5 | 150.96 | 166.96 | 167.44 |
| olmoe | 6 | 162.1 | 195.81 | 196.37 |
| olmoe | 7 | 187.31 | 225.92 | 226.14 |
| olmoe | 8 | 204.58 | 260.22 | 260.66 |
| qwen3 | 1 | 41.55 | 35.44 | 35.26 |
| qwen3 | 2 | 68.05 | 60.06 | 60.18 |
| qwen3 | 3 | 88.56 | 82.11 | 82.4 |
| qwen3 | 4 | 115.6 | 105.49 | 105.66 |
| qwen3 | 5 | 136.64 | 128.58 | 128.14 |
| qwen3 | 6 | 153.9 | 155.44 | 155.66 |
| qwen3 | 7 | 175.22 | 178.16 | 178.4 |
| qwen3 | 8 | 188.0 | 199.82 | 199.5 |
| qwen35 | 1 | 32.5 | 27.25 | 27.22 |
| qwen35 | 2 | 49.82 | 42.1 | 42.34 |
| qwen35 | 3 | 66.51 | 57.33 | 57.57 |
| qwen35 | 4 | 84.35 | 73.31 | 73.36 |
| qwen35 | 5 | 101.07 | 88.45 | 88.77 |
| qwen35 | 6 | 114.37 | 102.4 | 102.59 |
| qwen35 | 7 | 133.7 | 120.67 | 120.43 |
| qwen35 | 8 | 150.0 | 137.97 | 138.35 |
| olmoe | 16 | 260.77 | 261.3 |  |
| olmoe | 128 | 307.09 | 307.1 |  |
| olmoe | 1024 | 369.26 | 368.22 |  |
| olmoe | 8192 | 1521.23 | 1520.59 |  |
| qwen3 | 16 | 280.1 | 279.66 |  |
| qwen3 | 128 | 446.58 | 446.66 |  |
| qwen3 | 1024 | 494.24 | 494.05 |  |
| qwen3 | 8192 | 1317.55 | 1315.06 |  |
| qwen35 | 16 | 245.02 | 244.7 |  |
| qwen35 | 128 | 574.42 | 575.09 |  |
| qwen35 | 1024 | 626.53 | 626.22 |  |
| qwen35 | 8192 | 1176.06 | 1178.67 |  |

## Determinism (bitwise-identical replays)

Every arm, shape and T replayed bitwise identically.
