# flashinfer_frost backend: vLLM tests and same-tactic parity (one H100)

| criterion | result |
|---|---|
| tests_pass | True |
| same_tactic_parity | False |

## vLLM tests (latest run per module)

| module | run | passed | failed | skipped |
|---|---|---|---|---|
| test_flashinfer_cutedsl_sm90_moe | vllm-tests | 35 | 0 | 0 |
| test_flashinfer_frost_moe | gpu-tests | 45 | 0 | 0 |
| test_unquantized_backend_selection | gpu-tests | 70 | 0 | 6 |

Every run: {"vllm-tests": {"tests": 156, "failures": 42, "errors": 0, "skipped": 6, "failed": ["test_flashinfer_frost_moe[small-1]", "test_flashinfer_frost_moe[small-2]", "test_flashinfer_frost_moe[small-3]", "test_flashinfer_frost_moe[small-4]", "test_flashinfer_frost_moe[small-5]", "test_flashinfer_frost_moe[small-8]", "test_flashinfer_frost_moe[small-16]", "test_flashinfer_frost_moe[small-64]", "test_flashinfer_frost_moe[olmoe-1]", "test_flashinfer_frost_moe[olmoe-2]", "test_flashinfer_frost_moe[olmoe-3]", "test_flashinfer_frost_moe[olmoe-4]", "test_flashinfer_frost_moe[olmoe-5]", "test_flashinfer_frost_moe[olmoe-8]", "test_flashinfer_frost_moe[olmoe-16]", "test_flashinfer_frost_moe[olmoe-64]", "test_flashinfer_frost_moe[qwen3-30b-a3b-1]", "test_flashinfer_frost_moe[qwen3-30b-a3b-2]", "test_flashinfer_frost_moe[qwen3-30b-a3b-3]", "test_flashinfer_frost_moe[qwen3-30b-a3b-4]", "test_flashinfer_frost_moe[qwen3-30b-a3b-5]", "test_flashinfer_frost_moe[qwen3-30b-a3b-8]", "test_flashinfer_frost_moe[qwen3-30b-a3b-16]", "test_flashinfer_frost_moe[qwen3-30b-a3b-64]", "test_flashinfer_frost_moe[qwen3.5-35b-a3b-1]", "test_flashinfer_frost_moe[qwen3.5-35b-a3b-2]", "test_flashinfer_frost_moe[qwen3.5-35b-a3b-3]", "test_flashinfer_frost_moe[qwen3.5-35b-a3b-4]", "test_flashinfer_frost_moe[qwen3.5-35b-a3b-5]", "test_flashinfer_frost_moe[qwen3.5-35b-a3b-8]", "test_flashinfer_frost_moe[qwen3.5-35b-a3b-16]", "test_flashinfer_frost_moe[qwen3.5-35b-a3b-64]", "test_flashinfer_frost_moe_agrees_with_cutedsl[1]", "test_flashinfer_frost_moe_agrees_with_cutedsl[4]", "test_flashinfer_frost_moe_agrees_with_cutedsl[8]", "test_flashinfer_frost_moe_cutoff[4-4-frost]", "test_flashinfer_frost_moe_cutoff[4-5-cutedsl]", "test_flashinfer_frost_moe_autotune_tunes_every_frost_size", "test_flashinfer_frost_moe_cuda_graph[1]", "test_flashinfer_frost_moe_cuda_graph[3]", "test_flashinfer_frost_moe_cuda_graph[8]", "test_flashinfer_frost_moe_is_deterministic"]}, "gpu-tests": {"tests": 121, "failures": 0, "errors": 0, "skipped": 6, "failed": []}}

## Same tactic: Frost on CuTeDSL's weights vs stock Frost (base/arm per group)

| shape | tokens | tactic | event | wall | lo | hi | within |
|---|---|---|---|---|---|---|---|
| olmoe | 1 | ('ffma', 1, 1) | 0.9944 | 0.9994 | 0.9887 | 1.0036 | True |
| olmoe | 2 | ('ffma', 1, 1) | 1.0027 | 1.0036 | 0.996 | 1.0181 | True |
| olmoe | 3 | ('ffma', 1, 1) | 1.0003 | 0.9996 | 0.993 | 1.0038 | True |
| olmoe | 4 | ('ffma', 4, 1) | 0.9978 | 0.9971 | 0.9954 | 1.0067 | True |
| olmoe | 5 | ('ffma', 1, 1) | 1.0035 | 1.0053 | 0.9956 | 1.007 | True |
| olmoe | 6 | ('ffma', 2, 1) | 1.0003 | 1.0007 | 0.9981 | 1.0017 | True |
| olmoe | 6 | ('ffma', 8, 1) | 1.0067 | 1.0059 | 1.0029 | 1.0104 | True |
| olmoe | 8 | ('ffma', 4, 1) | 1.0046 | 1.0043 | 0.9926 | 1.0084 | True |
| qwen3 | 1 | ('ffma', 1, 2) | 1.0105 | 1.008 | 0.9985 | 1.0175 | True |
| qwen3 | 2 | ('ffma', 2, 1) | 1.0069 | 1.0056 | 0.9953 | 1.0111 | True |
| qwen3 | 2 | ('ffma', 4, 1) | 0.9982 | 0.9997 | 0.9936 | 1.0034 | True |
| qwen3 | 3 | ('ffma', 2, 1) | 1.0006 | 1.0004 | 0.9969 | 1.0077 | True |
| qwen3 | 4 | ('ffma', 8, 1) | 0.9943 | 0.9946 | 0.9888 | 1.001 | True |
| qwen3 | 5 | ('ffma', 1, 1) | 0.9989 | 1.0006 | 0.9966 | 1.0072 | True |
| qwen3 | 6 | ('ffma', 4, 1) | 0.997 | 0.9971 | 0.9958 | 1.0005 | True |
| qwen3 | 8 | ('ffma', 4, 1) | 1.0025 | 1.0016 | 0.9987 | 1.0102 | True |
| qwen35 | 1 | ('ffma', 1, 1) | 1.0032 | 0.9968 | 0.9799 | 1.0112 | False |
| qwen35 | 1 | ('ffma', 1, 2) | 0.9984 | 1.0041 | 0.9915 | 1.0264 | False |
| qwen35 | 2 | ('ffma', 1, 1) | 0.9996 | 1.0032 | 0.9911 | 1.012 | True |
| qwen35 | 3 | ('ffma', 2, 1) | 1.0011 | 0.9998 | 0.9939 | 1.0097 | True |
| qwen35 | 3 | ('ffma', 4, 1) | 1.0008 | 0.9974 | 0.9859 | 1.0048 | True |
| qwen35 | 4 | ('ffma', 4, 1) | 0.9951 | 0.9936 | 0.9898 | 1.0225 | False |
| qwen35 | 5 | ('ffma', 2, 1) | 0.9998 | 0.9983 | 0.9891 | 1.0035 | True |
| qwen35 | 6 | ('ffma', 2, 1) | 1.0039 | 1.0033 | 1.0011 | 1.0077 | True |
| qwen35 | 6 | ('ffma', 2, 2) | 1.0008 | 0.9985 | 0.9932 | 1.0043 | True |
| qwen35 | 8 | ('ffma', 4, 1) | 0.9992 | 0.9986 | 0.9962 | 1.0034 | True |
| qwen35 | 8 | ('ffma', 4, 2) | 0.9998 | 0.9994 | 0.9962 | 1.003 | True |

## Autotuned: median latency (us, CUDA-graph replay, cold L2)

| shape | tokens | cutedsl | frost | frost_il |
|---|---|---|---|---|
| olmoe | 1 | 52.7 | 46.24 | 45.84 |
| olmoe | 2 | 82.62 | 75.94 | 76.13 |
| olmoe | 3 | 109.46 | 107.02 | 107.18 |
| olmoe | 4 | 138.66 | 133.46 | 133.31 |
| olmoe | 5 | 150.37 | 167.07 | 167.81 |
| olmoe | 6 | 162.06 | 192.8 | 196.13 |
| olmoe | 8 | 201.82 | 249.58 | 250.82 |
| qwen3 | 1 | 44.9 | 38.06 | 38.46 |
| qwen3 | 2 | 70.02 | 62.66 | 62.42 |
| qwen3 | 3 | 89.42 | 83.62 | 83.47 |
| qwen3 | 4 | 115.36 | 110.26 | 110.37 |
| qwen3 | 5 | 137.3 | 128.69 | 128.77 |
| qwen3 | 6 | 151.46 | 153.07 | 153.26 |
| qwen3 | 8 | 185.23 | 195.68 | 195.68 |
| qwen35 | 1 | 35.7 | 30.4 | 30.02 |
| qwen35 | 2 | 52.02 | 45.06 | 45.2 |
| qwen35 | 3 | 68.74 | 59.68 | 59.7 |
| qwen35 | 4 | 85.62 | 75.09 | 74.78 |
| qwen35 | 5 | 102.66 | 90.13 | 90.22 |
| qwen35 | 6 | 111.49 | 101.5 | 101.82 |
| qwen35 | 8 | 147.17 | 134.69 | 134.88 |

## Autotuned: Frost on CuTeDSL's weights vs stock Frost

| shape | tokens | pair | event | wall | lo | hi | within |
|---|---|---|---|---|---|---|---|
| olmoe | 1 | frost_il/frost | 1.0052 | 1.0033 | 1.0002 | 1.0115 | True |
| olmoe | 2 | frost_il/frost | 1.0043 | 1.0022 | 0.9975 | 1.0063 | True |
| olmoe | 3 | frost_il/frost | 1.0 | 0.9998 | 0.9948 | 1.0045 | True |
| olmoe | 4 | frost_il/frost | 1.001 | 1.0014 | 0.9944 | 1.0085 | True |
| olmoe | 5 | frost_il/frost | 1.0012 | 1.0008 | 0.9897 | 1.0067 | True |
| olmoe | 6 | frost_il/frost | 0.9855 | 0.9883 | 0.9586 | 1.0064 | False |
| olmoe | 8 | frost_il/frost | 1.0048 | 1.0029 | 0.995 | 1.0093 | True |
| qwen3 | 1 | frost_il/frost | 0.9896 | 0.9905 | 0.9855 | 1.0049 | True |
| qwen3 | 2 | frost_il/frost | 1.0056 | 1.0027 | 0.9959 | 1.0095 | True |
| qwen3 | 3 | frost_il/frost | 1.0017 | 1.0053 | 0.997 | 1.0103 | True |
| qwen3 | 4 | frost_il/frost | 0.9939 | 0.9934 | 0.9897 | 1.0007 | True |
| qwen3 | 5 | frost_il/frost | 0.9995 | 0.9968 | 0.9939 | 1.0047 | True |
| qwen3 | 6 | frost_il/frost | 0.9987 | 1.0005 | 0.9928 | 1.0026 | True |
| qwen3 | 8 | frost_il/frost | 1.0006 | 0.9984 | 0.9971 | 1.0024 | True |
| qwen35 | 1 | frost_il/frost | 1.0021 | 1.0078 | 0.9905 | 1.0272 | False |
| qwen35 | 2 | frost_il/frost | 0.9986 | 0.9948 | 0.9898 | 1.0022 | True |
| qwen35 | 3 | frost_il/frost | 1.0016 | 1.0004 | 0.9941 | 1.0053 | True |
| qwen35 | 4 | frost_il/frost | 1.0041 | 1.0041 | 0.9949 | 1.0076 | True |
| qwen35 | 5 | frost_il/frost | 0.9997 | 0.9991 | 0.9957 | 1.0035 | True |
| qwen35 | 6 | frost_il/frost | 0.9979 | 1.0006 | 0.9969 | 1.0037 | True |
| qwen35 | 8 | frost_il/frost | 1.0015 | 1.0019 | 0.9971 | 1.0037 | True |

## Autotuned: against CuTeDSL (accept = >= 1.05x both clocks in every group)

| shape | tokens | arm | event | wall | min_event | min_wall | accept |
|---|---|---|---|---|---|---|---|
| olmoe | 1 | frost | 1.1437 | 1.103 | 1.1276 | 1.0931 | True |
| olmoe | 1 | frost_il | 1.1513 | 1.1066 | 1.1318 | 1.0984 | True |
| olmoe | 2 | frost | 1.0773 | 1.0643 | 1.0327 | 1.0238 | False |
| olmoe | 2 | frost_il | 1.0832 | 1.0672 | 1.0332 | 1.0302 | False |
| olmoe | 3 | frost | 1.0227 | 1.0181 | 0.9504 | 0.9589 | False |
| olmoe | 3 | frost_il | 1.0212 | 1.0179 | 0.9504 | 0.959 | False |
| olmoe | 4 | frost | 1.0329 | 1.0302 | 0.995 | 0.9946 | False |
| olmoe | 4 | frost_il | 1.0381 | 1.0387 | 0.996 | 0.9986 | False |
| olmoe | 5 | frost | 0.9016 | 0.9077 | 0.8558 | 0.8705 | False |
| olmoe | 5 | frost_il | 0.8961 | 0.9036 | 0.8557 | 0.8684 | False |
| olmoe | 6 | frost | 0.8324 | 0.8461 | 0.8175 | 0.8323 | False |
| olmoe | 6 | frost_il | 0.8304 | 0.8458 | 0.8036 | 0.8197 | False |
| olmoe | 8 | frost | 0.8086 | 0.8227 | 0.7964 | 0.809 | False |
| olmoe | 8 | frost_il | 0.8155 | 0.8274 | 0.8002 | 0.8114 | False |
| qwen3 | 1 | frost | 1.1809 | 1.1256 | 1.1648 | 1.1097 | True |
| qwen3 | 1 | frost_il | 1.1692 | 1.1152 | 1.1656 | 1.1139 | True |
| qwen3 | 2 | frost | 1.1168 | 1.0909 | 1.1062 | 1.0876 | True |
| qwen3 | 2 | frost_il | 1.1218 | 1.0954 | 1.1167 | 1.0905 | True |
| qwen3 | 3 | frost | 1.0798 | 1.0668 | 1.0609 | 1.0491 | False |
| qwen3 | 3 | frost_il | 1.0894 | 1.0726 | 1.0577 | 1.0477 | False |
| qwen3 | 4 | frost | 1.0394 | 1.0314 | 1.0212 | 1.0168 | False |
| qwen3 | 4 | frost_il | 1.033 | 1.0285 | 1.0115 | 1.0063 | False |
| qwen3 | 5 | frost | 1.0669 | 1.0596 | 1.0497 | 1.0379 | False |
| qwen3 | 5 | frost_il | 1.0662 | 1.0563 | 1.052 | 1.0425 | False |
| qwen3 | 6 | frost | 0.9898 | 0.9925 | 0.9454 | 0.9498 | False |
| qwen3 | 6 | frost_il | 0.9924 | 0.9926 | 0.9443 | 0.9513 | False |
| qwen3 | 8 | frost | 0.9243 | 0.9297 | 0.8849 | 0.8957 | False |
| qwen3 | 8 | frost_il | 0.9248 | 0.9307 | 0.8871 | 0.8951 | False |
| qwen35 | 1 | frost | 1.1767 | 1.1073 | 1.1536 | 1.1051 | True |
| qwen35 | 1 | frost_il | 1.1823 | 1.1145 | 1.1767 | 1.1093 | True |
| qwen35 | 2 | frost | 1.166 | 1.1227 | 1.1545 | 1.1152 | True |
| qwen35 | 2 | frost_il | 1.1621 | 1.1169 | 1.1447 | 1.1081 | True |
| qwen35 | 3 | frost | 1.1524 | 1.1184 | 1.1477 | 1.1108 | True |
| qwen35 | 3 | frost_il | 1.1546 | 1.1189 | 1.149 | 1.1165 | True |
| qwen35 | 4 | frost | 1.1402 | 1.1113 | 1.1376 | 1.1087 | True |
| qwen35 | 4 | frost_il | 1.143 | 1.1147 | 1.1378 | 1.1108 | True |
| qwen35 | 5 | frost | 1.1261 | 1.108 | 1.0406 | 1.0355 | False |
| qwen35 | 5 | frost_il | 1.1257 | 1.1081 | 1.0361 | 1.032 | False |
| qwen35 | 6 | frost | 1.0955 | 1.0779 | 1.0508 | 1.0444 | False |
| qwen35 | 6 | frost_il | 1.0929 | 1.0762 | 1.0517 | 1.0483 | False |
| qwen35 | 8 | frost | 1.0737 | 1.0675 | 1.0459 | 1.04 | False |
| qwen35 | 8 | frost_il | 1.0776 | 1.0696 | 1.0475 | 1.043 | False |

## Determinism (bitwise-identical replays)

Every arm, shape and T replayed bitwise identically.

## Frost tactics selected per T

| shape | tokens | frost | frost_il |
|---|---|---|---|
| olmoe | 1 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| olmoe | 2 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| olmoe | 3 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| olmoe | 4 | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| olmoe | 5 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| olmoe | 6 | ["('ffma', 2, 1)"] | ["('ffma', 8, 1)"] |
| olmoe | 8 | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| qwen3 | 1 | ["('ffma', 1, 2)"] | ["('ffma', 1, 2)"] |
| qwen3 | 2 | ["('ffma', 4, 1)"] | ["('ffma', 2, 1)"] |
| qwen3 | 3 | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] |
| qwen3 | 4 | ["('ffma', 8, 1)"] | ["('ffma', 8, 1)"] |
| qwen3 | 5 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| qwen3 | 6 | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| qwen3 | 8 | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| qwen35 | 1 | ["('ffma', 1, 2)"] | ["('ffma', 1, 1)"] |
| qwen35 | 2 | ["('ffma', 1, 1)"] | ["('ffma', 1, 1)"] |
| qwen35 | 3 | ["('ffma', 4, 1)"] | ["('ffma', 2, 1)"] |
| qwen35 | 4 | ["('ffma', 4, 1)"] | ["('ffma', 4, 1)"] |
| qwen35 | 5 | ["('ffma', 2, 1)"] | ["('ffma', 2, 1)"] |
| qwen35 | 6 | ["('ffma', 2, 1)"] | ["('ffma', 2, 2)"] |
| qwen35 | 8 | ["('ffma', 4, 2)"] | ["('ffma', 4, 1)"] |
