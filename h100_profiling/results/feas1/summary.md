# Shared-weight feasibility: Frost on the CuTeDSL layer's own weights (one H100)

| criterion | result |
|---|---|
| tests_pass | True |
| bitwise | True |
| parity | False |
| keeps_advantage | True |

## FlashInfer tests (patch + BF16 regression subset)

{"tests": 45, "failures": 0, "errors": 0, "skipped": 0, "failed": []}

## Median latency (us, CUDA-graph replay, cold L2)

| shape | tokens | cutedsl | frost | frost_il | frost_il_out |
|---|---|---|---|---|---|
| olmoe | 1 | 49.94 | 43.47 | 43.14 | 43.07 |
| olmoe | 2 | 82.14 | 74.21 | 73.97 | 74.02 |
| olmoe | 3 | 110.38 | 106.03 | 106.05 | 105.95 |
| olmoe | 4 | 141.46 | 133.71 | 133.62 | 133.9 |
| olmoe | 5 | 151.66 | 166.91 | 164.32 | 164.21 |
| olmoe | 6 | 161.7 | 188.98 | 189.22 | 189.17 |
| olmoe | 8 | 205.34 | 252.61 | 252.85 | 252.86 |
| qwen3 | 1 | 41.87 | 35.66 | 35.55 | 35.3 |
| qwen3 | 2 | 68.67 | 60.56 | 60.48 | 60.4 |
| qwen3 | 3 | 88.72 | 82.29 | 82.42 | 82.27 |
| qwen3 | 4 | 116.53 | 112.18 | 112.34 | 112.62 |
| qwen3 | 5 | 137.34 | 129.73 | 128.78 | 129.06 |
| qwen3 | 6 | 153.78 | 156.11 | 155.55 | 155.52 |
| qwen3 | 8 | 188.9 | 199.82 | 199.18 | 199.44 |
| qwen35 | 1 | 32.9 | 27.57 | 28.02 | 27.73 |
| qwen35 | 2 | 50.67 | 42.94 | 42.98 | 42.94 |
| qwen35 | 3 | 66.8 | 58.06 | 58.05 | 57.89 |
| qwen35 | 4 | 84.61 | 73.26 | 73.58 | 73.54 |
| qwen35 | 5 | 101.54 | 90.66 | 90.53 | 90.5 |
| qwen35 | 6 | 114.38 | 100.32 | 100.75 | 100.93 |
| qwen35 | 8 | 150.64 | 134.69 | 134.34 | 134.69 |

## Parity (base/arm per group; within = every group on both clocks in (0.98, 1.02))

| shape | tokens | pair | event | wall | lo | hi | within |
|---|---|---|---|---|---|---|---|
| olmoe | 1 | frost_il/frost | 1.0044 | 1.0022 | 0.9978 | 1.0082 | True |
| olmoe | 1 | frost_il_out/frost_il | 1.0015 | 1.0 | 0.9959 | 1.0056 | True |
| olmoe | 2 | frost_il/frost | 1.007 | 1.0052 | 0.9976 | 1.0096 | True |
| olmoe | 2 | frost_il_out/frost_il | 0.9994 | 0.9997 | 0.9972 | 1.0014 | True |
| olmoe | 3 | frost_il/frost | 1.0027 | 1.0023 | 0.9976 | 1.0064 | True |
| olmoe | 3 | frost_il_out/frost_il | 0.9997 | 1.0007 | 0.9994 | 1.0009 | True |
| olmoe | 4 | frost_il/frost | 1.0012 | 1.0015 | 0.9989 | 1.0098 | True |
| olmoe | 4 | frost_il_out/frost_il | 0.9978 | 0.9979 | 0.9967 | 1.0002 | True |
| olmoe | 5 | frost_il/frost | 1.0146 | 1.0136 | 0.9819 | 1.0323 | False |
| olmoe | 5 | frost_il_out/frost_il | 1.0007 | 1.0005 | 0.9994 | 1.0015 | True |
| olmoe | 6 | frost_il/frost | 0.9987 | 0.9998 | 0.9947 | 1.0049 | True |
| olmoe | 6 | frost_il_out/frost_il | 0.9998 | 0.9996 | 0.999 | 1.0013 | True |
| olmoe | 8 | frost_il/frost | 0.9996 | 1.0003 | 0.9978 | 1.0044 | True |
| olmoe | 8 | frost_il_out/frost_il | 0.9992 | 0.9985 | 0.9984 | 0.9999 | True |
| qwen3 | 1 | frost_il/frost | 1.0014 | 1.0008 | 0.9955 | 1.0154 | True |
| qwen3 | 1 | frost_il_out/frost_il | 1.0018 | 1.0013 | 0.9988 | 1.0082 | True |
| qwen3 | 2 | frost_il/frost | 0.9997 | 0.9999 | 0.9943 | 1.0081 | True |
| qwen3 | 2 | frost_il_out/frost_il | 1.0013 | 0.9999 | 0.9987 | 1.0024 | True |
| qwen3 | 3 | frost_il/frost | 1.0024 | 1.0016 | 0.9984 | 1.0131 | True |
| qwen3 | 3 | frost_il_out/frost_il | 1.0019 | 1.0016 | 1.0004 | 1.0041 | True |
| qwen3 | 4 | frost_il/frost | 1.0077 | 1.0072 | 0.9889 | 1.0157 | True |
| qwen3 | 4 | frost_il_out/frost_il | 0.9975 | 0.9979 | 0.9957 | 0.9996 | True |
| qwen3 | 5 | frost_il/frost | 1.0023 | 1.0008 | 0.9995 | 1.0073 | True |
| qwen3 | 5 | frost_il_out/frost_il | 0.9993 | 0.999 | 0.9979 | 1.0008 | True |
| qwen3 | 6 | frost_il/frost | 1.0036 | 1.0033 | 1.0012 | 1.0052 | True |
| qwen3 | 6 | frost_il_out/frost_il | 0.9996 | 0.9998 | 0.9985 | 1.0018 | True |
| qwen3 | 8 | frost_il/frost | 1.001 | 1.0005 | 0.9994 | 1.0032 | True |
| qwen3 | 8 | frost_il_out/frost_il | 0.999 | 0.9994 | 0.9983 | 1.0002 | True |
| qwen35 | 1 | frost_il/frost | 0.9779 | 0.9853 | 0.9711 | 1.0087 | False |
| qwen35 | 1 | frost_il_out/frost_il | 1.0087 | 1.0072 | 1.0031 | 1.0167 | True |
| qwen35 | 2 | frost_il/frost | 0.9993 | 0.9998 | 0.9986 | 1.0089 | True |
| qwen35 | 2 | frost_il_out/frost_il | 1.0 | 0.9983 | 0.9938 | 1.0007 | True |
| qwen35 | 3 | frost_il/frost | 1.0008 | 1.0007 | 0.9945 | 1.0107 | True |
| qwen35 | 3 | frost_il_out/frost_il | 1.0027 | 1.0033 | 0.9969 | 1.0062 | True |
| qwen35 | 4 | frost_il/frost | 0.994 | 0.9955 | 0.9917 | 1.0024 | True |
| qwen35 | 4 | frost_il_out/frost_il | 1.0007 | 1.0019 | 0.9996 | 1.0039 | True |
| qwen35 | 5 | frost_il/frost | 1.0014 | 1.0002 | 0.9956 | 1.0045 | True |
| qwen35 | 5 | frost_il_out/frost_il | 1.0006 | 1.0003 | 0.9997 | 1.0025 | True |
| qwen35 | 6 | frost_il/frost | 1.0042 | 1.0026 | 0.9935 | 1.0133 | True |
| qwen35 | 6 | frost_il_out/frost_il | 0.9984 | 0.9989 | 0.997 | 0.9993 | True |
| qwen35 | 8 | frost_il/frost | 1.0031 | 1.0024 | 0.9969 | 1.0082 | True |
| qwen35 | 8 | frost_il_out/frost_il | 1.0008 | 1.0002 | 0.9969 | 1.0034 | True |

## Against CuTeDSL (accept = >= 1.05x both clocks in every group)

| shape | tokens | arm | event | wall | min_event | min_wall | accept |
|---|---|---|---|---|---|---|---|
| olmoe | 1 | frost | 1.1512 | 1.1161 | 1.1476 | 1.1131 | True |
| olmoe | 1 | frost_il | 1.1589 | 1.121 | 1.1527 | 1.116 | True |
| olmoe | 1 | frost_il_out | 1.1606 | 1.1216 | 1.1484 | 1.1114 | True |
| olmoe | 2 | frost | 1.09 | 1.0761 | 1.0609 | 1.0527 | True |
| olmoe | 2 | frost_il | 1.0958 | 1.0803 | 1.0711 | 1.0582 | True |
| olmoe | 2 | frost_il_out | 1.0928 | 1.0795 | 1.0697 | 1.0579 | True |
| olmoe | 3 | frost | 1.041 | 1.0368 | 0.9725 | 0.9747 | False |
| olmoe | 3 | frost_il | 1.0409 | 1.0362 | 0.9701 | 0.9728 | False |
| olmoe | 3 | frost_il_out | 1.0418 | 1.037 | 0.9698 | 0.9729 | False |
| olmoe | 4 | frost | 1.0563 | 1.0507 | 1.0143 | 1.0131 | False |
| olmoe | 4 | frost_il | 1.0576 | 1.0523 | 1.0202 | 1.0189 | False |
| olmoe | 4 | frost_il_out | 1.0547 | 1.0496 | 1.0183 | 1.0172 | False |
| olmoe | 5 | frost | 0.9086 | 0.915 | 0.8419 | 0.855 | False |
| olmoe | 5 | frost_il | 0.924 | 0.9291 | 0.8625 | 0.873 | False |
| olmoe | 5 | frost_il_out | 0.924 | 0.9288 | 0.863 | 0.8735 | False |
| olmoe | 6 | frost | 0.8572 | 0.8668 | 0.8239 | 0.835 | False |
| olmoe | 6 | frost_il | 0.8585 | 0.8678 | 0.8217 | 0.8329 | False |
| olmoe | 6 | frost_il_out | 0.8588 | 0.8689 | 0.8211 | 0.832 | False |
| olmoe | 8 | frost | 0.8126 | 0.8232 | 0.7961 | 0.8063 | False |
| olmoe | 8 | frost_il | 0.8155 | 0.826 | 0.7944 | 0.8049 | False |
| olmoe | 8 | frost_il_out | 0.8142 | 0.8247 | 0.794 | 0.8046 | False |
| qwen3 | 1 | frost | 1.1757 | 1.1257 | 1.1664 | 1.1203 | True |
| qwen3 | 1 | frost_il | 1.1845 | 1.1314 | 1.1675 | 1.1212 | True |
| qwen3 | 1 | frost_il_out | 1.1864 | 1.1348 | 1.1696 | 1.1227 | True |
| qwen3 | 2 | frost | 1.1331 | 1.1092 | 1.129 | 1.1054 | True |
| qwen3 | 2 | frost_il | 1.1373 | 1.1153 | 1.1225 | 1.1015 | True |
| qwen3 | 2 | frost_il_out | 1.1395 | 1.1149 | 1.1234 | 1.1 | True |
| qwen3 | 3 | frost | 1.0858 | 1.0726 | 1.0692 | 1.0597 | True |
| qwen3 | 3 | frost_il | 1.1 | 1.0849 | 1.0729 | 1.0626 | True |
| qwen3 | 3 | frost_il_out | 1.1036 | 1.0882 | 1.075 | 1.0643 | True |
| qwen3 | 4 | frost | 1.0415 | 1.0379 | 1.0185 | 1.0165 | False |
| qwen3 | 4 | frost_il | 1.038 | 1.0331 | 1.0299 | 1.0276 | False |
| qwen3 | 4 | frost_il_out | 1.0375 | 1.0326 | 1.0274 | 1.0245 | False |
| qwen3 | 5 | frost | 1.0587 | 1.053 | 1.0468 | 1.0416 | False |
| qwen3 | 5 | frost_il | 1.0665 | 1.0596 | 1.0463 | 1.0413 | False |
| qwen3 | 5 | frost_il_out | 1.0642 | 1.0581 | 1.0454 | 1.0399 | False |
| qwen3 | 6 | frost | 0.982 | 0.9843 | 0.9578 | 0.9612 | False |
| qwen3 | 6 | frost_il | 0.9845 | 0.9867 | 0.9628 | 0.9652 | False |
| qwen3 | 6 | frost_il_out | 0.9856 | 0.9884 | 0.9642 | 0.9657 | False |
| qwen3 | 8 | frost | 0.9453 | 0.9478 | 0.8744 | 0.8833 | False |
| qwen3 | 8 | frost_il | 0.9483 | 0.9506 | 0.8753 | 0.8838 | False |
| qwen3 | 8 | frost_il_out | 0.9471 | 0.95 | 0.8744 | 0.8822 | False |
| qwen35 | 1 | frost | 1.1911 | 1.13 | 1.1809 | 1.1187 | True |
| qwen35 | 1 | frost_il | 1.1742 | 1.1159 | 1.1568 | 1.1085 | True |
| qwen35 | 1 | frost_il_out | 1.1864 | 1.1269 | 1.1614 | 1.1119 | True |
| qwen35 | 2 | frost | 1.1802 | 1.1382 | 1.1774 | 1.1355 | True |
| qwen35 | 2 | frost_il | 1.185 | 1.1386 | 1.1786 | 1.1339 | True |
| qwen35 | 2 | frost_il_out | 1.1788 | 1.1343 | 1.1734 | 1.132 | True |
| qwen35 | 3 | frost | 1.1505 | 1.1213 | 1.141 | 1.1125 | True |
| qwen35 | 3 | frost_il | 1.1521 | 1.122 | 1.1477 | 1.1188 | True |
| qwen35 | 3 | frost_il_out | 1.1551 | 1.1258 | 1.1509 | 1.1233 | True |
| qwen35 | 4 | frost | 1.1508 | 1.1293 | 1.147 | 1.1234 | True |
| qwen35 | 4 | frost_il | 1.1455 | 1.1212 | 1.1411 | 1.1179 | True |
| qwen35 | 4 | frost_il_out | 1.1463 | 1.1233 | 1.1416 | 1.1216 | True |
| qwen35 | 5 | frost | 1.1212 | 1.106 | 1.0443 | 1.0384 | False |
| qwen35 | 5 | frost_il | 1.1228 | 1.106 | 1.0471 | 1.0399 | False |
| qwen35 | 5 | frost_il_out | 1.1232 | 1.1075 | 1.0477 | 1.0402 | False |
| qwen35 | 6 | frost | 1.1399 | 1.1234 | 1.0504 | 1.0436 | False |
| qwen35 | 6 | frost_il | 1.1353 | 1.1174 | 1.0644 | 1.0553 | True |
| qwen35 | 6 | frost_il_out | 1.1333 | 1.1166 | 1.0632 | 1.0546 | True |
| qwen35 | 8 | frost | 1.0935 | 1.0857 | 1.0618 | 1.0532 | True |
| qwen35 | 8 | frost_il | 1.0974 | 1.0893 | 1.0585 | 1.0524 | True |
| qwen35 | 8 | frost_il_out | 1.0983 | 1.0894 | 1.0614 | 1.056 | True |

## Bitwise, sharing and memory

| shape | tokens | identical | fma_only | shared_w13 | shared_w2 | output_in_place | alloc_delta | mismatched |
|---|---|---|---|---|---|---|---|---|
| olmoe | 1 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| olmoe | 2 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| olmoe | 3 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| olmoe | 4 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| olmoe | 5 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| olmoe | 6 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| olmoe | 8 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen3 | 1 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen3 | 2 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen3 | 3 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen3 | 4 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen3 | 5 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen3 | 6 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen3 | 8 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen35 | 1 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen35 | 2 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen35 | 3 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen35 | 4 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen35 | 5 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen35 | 6 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |
| qwen35 | 8 | 96/96 | True | True | True | True | {'frost_il': 0, 'frost_il_out': 0} | [] |

## Determinism (bitwise-identical replays)

Every arm, shape and T replayed bitwise identically.

## Numerics (worst relative L2 against the FP32 reference; limit 0.02)

| shape | arm | tokens | rel_l2 | passed |
|---|---|---|---|---|
| olmoe | cutedsl | 5 | 0.002910073449753402 | True |
| olmoe | frost | 1 | 0.0037718780578799966 | True |
| olmoe | frost_il | 1 | 0.0037718780578799966 | True |
| olmoe | frost_il_out | 1 | 0.0037718780578799966 | True |
| qwen3 | cutedsl | 6 | 0.0029235790344446515 | True |
| qwen3 | frost | 2 | 0.003558023810344019 | True |
| qwen3 | frost_il | 2 | 0.003558023810344019 | True |
| qwen3 | frost_il_out | 2 | 0.003558023810344019 | True |
| qwen35 | cutedsl | 1 | 0.002992225979776554 | True |
| qwen35 | frost | 1 | 0.0036841740556562623 | True |
| qwen35 | frost_il | 1 | 0.0036841740556562623 | True |
| qwen35 | frost_il_out | 1 | 0.0036841740556562623 | True |

## Frost tactics selected per T

| shape | tokens | frost | frost_il | frost_il_out |
|---|---|---|---|---|
| olmoe | 1 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| olmoe | 2 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| olmoe | 3 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| olmoe | 4 | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| olmoe | 5 | ["('ffma', 1, 1)"] | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| olmoe | 6 | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| olmoe | 8 | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| qwen3 | 1 | ["('ffma', 1, 2)"] | ["('ffma', 1, 2)"] | ["('ffma', 1, 2)"] |
| qwen3 | 2 | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] |
| qwen3 | 3 | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] |
| qwen3 | 4 | ["('ffma', 8, 1)"] | ["('ffma', 8, 1)"] | ["('ffma', 8, 1)"] |
| qwen3 | 5 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| qwen3 | 6 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| qwen3 | 8 | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] |
| qwen35 | 1 | ["('ffma', 1, 1)"] | ["('ffma', 1, 2)"] | ["('ffma', 1, 2)"] |
| qwen35 | 2 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| qwen35 | 3 | ["('ffma', 2, 1)"] | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| qwen35 | 4 | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| qwen35 | 5 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| qwen35 | 6 | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] |
| qwen35 | 8 | ["('ffma', 4, 2)"] | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
