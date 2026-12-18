# Run 3: Frost vs vLLM's FlashInfer backends, decode through prefill (one H100)

## Median latency (us, CUDA-graph replay, cold L2)

| shape | tokens | frost | cutlass | cutedsl | triton_shipped |
|---|---|---|---|---|---|
| olmoe | 1 | 43.84 | 54.93 | 49.6 | 49.49 |
| olmoe | 2 | 73.39 | 84.5 | 79.97 | 80.64 |
| olmoe | 3 | 105.63 | 114.48 | 106.94 | 114.06 |
| olmoe | 4 | 131.36 | 137.84 | 136.69 | 142.69 |
| olmoe | 5 | 162.13 | 145.52 | 147.3 | 149.78 |
| olmoe | 6 | 190.14 | 156.46 | 159.3 | 161.55 |
| olmoe | 8 | 247.36 | 195.18 | 199.5 | 199.2 |
| olmoe | 16 |  | 248.72 | 253.23 | 250.98 |
| olmoe | 32 |  | 279.49 | 286.66 | 284.22 |
| olmoe | 64 |  | 285.14 | 292.64 | 294.26 |
| olmoe | 128 |  | 296.48 | 295.65 | 294.58 |
| olmoe | 256 |  | 312.99 | 301.41 | 305.68 |
| olmoe | 1024 |  | 403.3 | 359.01 | 397.1 |
| olmoe | 4096 |  | 971.15 | 807.3 | 1079.44 |
| olmoe | 8192 |  | 1866.5 | 1444.43 | 2065.17 |
| qwen3 | 1 | 35.62 | 48.78 | 42.13 | 42.38 |
| qwen3 | 2 | 59.42 | 74.91 | 67.12 | 67.65 |
| qwen3 | 3 | 81.52 | 92.8 | 87.12 | 90.94 |
| qwen3 | 4 | 108.86 | 117.65 | 113.31 | 115.5 |
| qwen3 | 5 | 126.27 | 135.62 | 134.51 | 134.11 |
| qwen3 | 6 | 154.03 | 150.18 | 151.06 | 148.48 |
| qwen3 | 8 | 196.08 | 181.63 | 184.98 | 177.34 |
| qwen3 | 16 |  | 264.19 | 270.24 | 261.23 |
| qwen3 | 32 |  | 374.61 | 384.51 | 366.02 |
| qwen3 | 64 |  | 409.57 | 421.23 | 407.44 |
| qwen3 | 128 |  | 421.74 | 431.62 | 423.9 |
| qwen3 | 256 |  | 437.62 | 438.21 | 435.65 |
| qwen3 | 1024 |  | 515.94 | 474.66 | 494.72 |
| qwen3 | 4096 |  | 886.13 | 750.06 | 923.74 |
| qwen3 | 8192 |  | 1600.11 | 1295.34 | 1687.65 |
| qwen35 | 1 | 28.0 | 49.76 | 33.28 | 34.24 |
| qwen35 | 2 | 43.01 | 60.3 | 49.7 | 48.98 |
| qwen35 | 3 | 57.65 | 75.36 | 66.22 | 64.58 |
| qwen35 | 4 | 72.99 | 89.58 | 83.17 | 83.3 |
| qwen35 | 5 | 87.33 | 110.45 | 99.63 | 94.26 |
| qwen35 | 6 | 98.99 | 117.15 | 112.9 | 104.94 |
| qwen35 | 8 | 132.58 | 147.09 | 148.43 | 144.77 |
| qwen35 | 16 |  | 239.41 | 240.98 | 230.66 |
| qwen35 | 32 |  | 357.09 | 365.17 | 346.93 |
| qwen35 | 64 |  | 477.78 | 489.62 | 474.34 |
| qwen35 | 128 |  | 544.14 | 555.22 | 539.95 |
| qwen35 | 256 |  | 564.1 | 573.63 | 560.38 |
| qwen35 | 1024 |  | 633.46 | 600.85 | 600.72 |
| qwen35 | 4096 |  | 888.86 | 777.31 | 843.79 |
| qwen35 | 8192 |  | 1353.78 | 1123.65 | 1297.89 |

## Same-card speedups (accept = >= 1.05x both clocks in every group)

| shape | tokens | pair | event | wall | min_event | min_wall | accept | reverse_accept |
|---|---|---|---|---|---|---|---|---|
| olmoe | 1 | frost/cutlass | 1.2548 | 1.2047 | 1.2506 | 1.194 | True | False |
| olmoe | 1 | frost/cutedsl | 1.1369 | 1.1037 | 1.1134 | 1.0908 | True | False |
| olmoe | 1 | cutlass/cutedsl | 0.9018 | 0.9208 | 0.8873 | 0.91 | False | True |
| olmoe | 1 | cutlass/triton_shipped | 0.901 | 0.9172 | 0.8868 | 0.9068 | False | True |
| olmoe | 2 | frost/cutlass | 1.1438 | 1.1271 | 1.104 | 1.0886 | True | False |
| olmoe | 2 | frost/cutedsl | 1.0843 | 1.0728 | 1.0402 | 1.0322 | False | False |
| olmoe | 2 | cutlass/cutedsl | 0.9428 | 0.9518 | 0.9414 | 0.9482 | False | False |
| olmoe | 2 | cutlass/triton_shipped | 0.9544 | 0.9572 | 0.9344 | 0.9392 | False | False |
| olmoe | 3 | frost/cutlass | 1.0914 | 1.0814 | 1.0546 | 1.0568 | True | False |
| olmoe | 3 | frost/cutedsl | 1.0195 | 1.0164 | 0.9565 | 0.9619 | False | False |
| olmoe | 3 | cutlass/cutedsl | 0.9342 | 0.9399 | 0.9069 | 0.9102 | False | False |
| olmoe | 3 | cutlass/triton_shipped | 0.9964 | 0.9949 | 0.9618 | 0.9605 | False | False |
| olmoe | 4 | frost/cutlass | 1.0512 | 1.0464 | 1.0107 | 1.0099 | False | False |
| olmoe | 4 | frost/cutedsl | 1.0406 | 1.036 | 1.0075 | 1.0061 | False | False |
| olmoe | 4 | cutlass/cutedsl | 0.9935 | 0.996 | 0.9797 | 0.9814 | False | False |
| olmoe | 4 | cutlass/triton_shipped | 1.0346 | 1.0309 | 1.0266 | 1.0253 | False | False |
| olmoe | 5 | frost/cutlass | 0.8983 | 0.9041 | 0.8567 | 0.8678 | False | True |
| olmoe | 5 | frost/cutedsl | 0.9103 | 0.918 | 0.8661 | 0.8756 | False | True |
| olmoe | 5 | cutlass/cutedsl | 1.0128 | 1.0133 | 1.011 | 1.0086 | False | False |
| olmoe | 5 | cutlass/triton_shipped | 1.0298 | 1.0267 | 1.0242 | 1.022 | False | False |
| olmoe | 6 | frost/cutlass | 0.8169 | 0.829 | 0.8041 | 0.8174 | False | False |
| olmoe | 6 | frost/cutedsl | 0.8304 | 0.8411 | 0.8186 | 0.8301 | False | True |
| olmoe | 6 | cutlass/cutedsl | 1.0164 | 1.0146 | 0.9689 | 0.9704 | False | False |
| olmoe | 6 | cutlass/triton_shipped | 1.0243 | 1.0196 | 0.9683 | 0.9697 | False | False |
| olmoe | 8 | frost/cutlass | 0.7891 | 0.8005 | 0.7816 | 0.7923 | False | True |
| olmoe | 8 | frost/cutedsl | 0.8072 | 0.8158 | 0.7964 | 0.8059 | False | True |
| olmoe | 8 | cutlass/cutedsl | 1.0208 | 1.0185 | 1.0185 | 1.0172 | False | False |
| olmoe | 8 | cutlass/triton_shipped | 1.0083 | 1.0083 | 1.0071 | 1.0062 | False | False |
| olmoe | 16 | cutlass/cutedsl | 1.0181 | 1.0176 | 1.005 | 1.0047 | False | False |
| olmoe | 16 | cutlass/triton_shipped | 1.0091 | 1.0077 | 0.9912 | 0.9919 | False | False |
| olmoe | 32 | cutlass/cutedsl | 1.0261 | 1.0253 | 1.0238 | 1.0228 | False | False |
| olmoe | 32 | cutlass/triton_shipped | 1.0164 | 1.0155 | 1.0155 | 1.0137 | False | False |
| olmoe | 64 | cutlass/cutedsl | 1.0263 | 1.0258 | 1.0248 | 1.0233 | False | False |
| olmoe | 64 | cutlass/triton_shipped | 1.0313 | 1.0299 | 1.0303 | 1.0296 | False | False |
| olmoe | 128 | cutlass/cutedsl | 0.9983 | 0.998 | 0.9969 | 0.9974 | False | False |
| olmoe | 128 | cutlass/triton_shipped | 0.9933 | 0.9941 | 0.9922 | 0.9912 | False | False |
| olmoe | 256 | cutlass/cutedsl | 0.9636 | 0.9652 | 0.9599 | 0.9611 | False | False |
| olmoe | 256 | cutlass/triton_shipped | 0.977 | 0.9778 | 0.9746 | 0.9749 | False | False |
| olmoe | 1024 | cutlass/cutedsl | 0.8841 | 0.8872 | 0.879 | 0.882 | False | True |
| olmoe | 1024 | cutlass/triton_shipped | 0.9863 | 0.9873 | 0.9803 | 0.9808 | False | False |
| olmoe | 4096 | cutlass/cutedsl | 0.8264 | 0.8299 | 0.8213 | 0.8236 | False | True |
| olmoe | 4096 | cutlass/triton_shipped | 1.1046 | 1.1035 | 1.0973 | 1.0965 | True | False |
| olmoe | 8192 | cutlass/cutedsl | 0.7739 | 0.7758 | 0.7593 | 0.7606 | False | True |
| olmoe | 8192 | cutlass/triton_shipped | 1.1102 | 1.1094 | 1.1054 | 1.1049 | True | False |
| qwen3 | 1 | frost/cutlass | 1.3815 | 1.2769 | 1.3614 | 1.2648 | True | False |
| qwen3 | 1 | frost/cutedsl | 1.18 | 1.1332 | 1.1779 | 1.131 | True | False |
| qwen3 | 1 | cutlass/cutedsl | 0.8636 | 0.8892 | 0.8408 | 0.8682 | False | True |
| qwen3 | 1 | cutlass/triton_shipped | 0.8648 | 0.8961 | 0.8482 | 0.8694 | False | True |
| qwen3 | 2 | frost/cutlass | 1.2598 | 1.2071 | 1.2561 | 1.2001 | True | False |
| qwen3 | 2 | frost/cutedsl | 1.1295 | 1.0984 | 1.1264 | 1.0958 | True | False |
| qwen3 | 2 | cutlass/cutedsl | 0.8945 | 0.909 | 0.8941 | 0.9023 | False | True |
| qwen3 | 2 | cutlass/triton_shipped | 0.903 | 0.9198 | 0.9007 | 0.9154 | False | True |
| qwen3 | 3 | frost/cutlass | 1.1562 | 1.1345 | 1.1234 | 1.1115 | True | False |
| qwen3 | 3 | frost/cutedsl | 1.0852 | 1.074 | 1.054 | 1.0466 | False | False |
| qwen3 | 3 | cutlass/cutedsl | 0.9386 | 0.9467 | 0.9372 | 0.9385 | False | False |
| qwen3 | 3 | cutlass/triton_shipped | 0.98 | 0.9803 | 0.9005 | 0.9152 | False | False |
| qwen3 | 4 | frost/cutlass | 1.0743 | 1.0702 | 1.0633 | 1.0526 | True | False |
| qwen3 | 4 | frost/cutedsl | 1.0409 | 1.0348 | 1.0255 | 1.0165 | False | False |
| qwen3 | 4 | cutlass/cutedsl | 0.9644 | 0.9669 | 0.9618 | 0.9627 | False | False |
| qwen3 | 4 | cutlass/triton_shipped | 0.9655 | 0.9693 | 0.9509 | 0.9539 | False | False |
| qwen3 | 5 | frost/cutlass | 1.0671 | 1.0611 | 1.0578 | 1.0478 | False | False |
| qwen3 | 5 | frost/cutedsl | 1.0607 | 1.0533 | 1.0492 | 1.0391 | False | False |
| qwen3 | 5 | cutlass/cutedsl | 0.9905 | 0.9914 | 0.9845 | 0.9854 | False | False |
| qwen3 | 5 | cutlass/triton_shipped | 0.9864 | 0.9856 | 0.9835 | 0.9845 | False | False |
| qwen3 | 6 | frost/cutlass | 0.9718 | 0.975 | 0.9501 | 0.9567 | False | False |
| qwen3 | 6 | frost/cutedsl | 0.9751 | 0.9782 | 0.9596 | 0.9645 | False | False |
| qwen3 | 6 | cutlass/cutedsl | 1.0084 | 1.0074 | 1.0034 | 1.0 | False | False |
| qwen3 | 6 | cutlass/triton_shipped | 0.9893 | 0.9876 | 0.9823 | 0.9846 | False | False |
| qwen3 | 8 | frost/cutlass | 0.9263 | 0.9292 | 0.8785 | 0.8872 | False | False |
| qwen3 | 8 | frost/cutedsl | 0.9434 | 0.9467 | 0.8746 | 0.8849 | False | False |
| qwen3 | 8 | cutlass/cutedsl | 1.0122 | 1.0107 | 0.9892 | 0.9905 | False | False |
| qwen3 | 8 | cutlass/triton_shipped | 0.9764 | 0.978 | 0.9661 | 0.9683 | False | False |
| qwen3 | 16 | cutlass/cutedsl | 1.0229 | 1.0223 | 1.0167 | 1.0133 | False | False |
| qwen3 | 16 | cutlass/triton_shipped | 0.9836 | 0.9854 | 0.9788 | 0.9782 | False | False |
| qwen3 | 32 | cutlass/cutedsl | 1.0264 | 1.0257 | 1.0249 | 1.0252 | False | False |
| qwen3 | 32 | cutlass/triton_shipped | 0.9797 | 0.9809 | 0.9699 | 0.9703 | False | False |
| qwen3 | 64 | cutlass/cutedsl | 1.0286 | 1.027 | 1.0268 | 1.025 | False | False |
| qwen3 | 64 | cutlass/triton_shipped | 0.996 | 0.996 | 0.9931 | 0.9926 | False | False |
| qwen3 | 128 | cutlass/cutedsl | 1.0238 | 1.0229 | 1.0217 | 1.02 | False | False |
| qwen3 | 128 | cutlass/triton_shipped | 1.0045 | 1.0044 | 1.0034 | 1.0025 | False | False |
| qwen3 | 256 | cutlass/cutedsl | 1.0014 | 1.0014 | 0.9973 | 0.9978 | False | False |
| qwen3 | 256 | cutlass/triton_shipped | 0.996 | 0.9959 | 0.9901 | 0.99 | False | False |
| qwen3 | 1024 | cutlass/cutedsl | 0.9197 | 0.9213 | 0.9174 | 0.9198 | False | True |
| qwen3 | 1024 | cutlass/triton_shipped | 0.9584 | 0.9592 | 0.9557 | 0.957 | False | False |
| qwen3 | 4096 | cutlass/cutedsl | 0.8436 | 0.8462 | 0.8186 | 0.8219 | False | True |
| qwen3 | 4096 | cutlass/triton_shipped | 1.0436 | 1.0431 | 1.0375 | 1.037 | False | False |
| qwen3 | 8192 | cutlass/cutedsl | 0.8111 | 0.8127 | 0.7866 | 0.7885 | False | True |
| qwen3 | 8192 | cutlass/triton_shipped | 1.0603 | 1.0595 | 1.0547 | 1.054 | True | False |
| qwen35 | 1 | frost/cutlass | 1.7737 | 1.5279 | 1.7432 | 1.5009 | True | False |
| qwen35 | 1 | frost/cutedsl | 1.194 | 1.1299 | 1.1764 | 1.1087 | True | False |
| qwen35 | 1 | cutlass/cutedsl | 0.6682 | 0.7396 | 0.658 | 0.7267 | False | True |
| qwen35 | 1 | cutlass/triton_shipped | 0.6886 | 0.7527 | 0.681 | 0.7502 | False | True |
| qwen35 | 2 | frost/cutlass | 1.4144 | 1.3155 | 1.3964 | 1.3101 | True | False |
| qwen35 | 2 | frost/cutedsl | 1.1608 | 1.1212 | 1.1551 | 1.1161 | True | False |
| qwen35 | 2 | cutlass/cutedsl | 0.8204 | 0.8498 | 0.8116 | 0.8452 | False | True |
| qwen35 | 2 | cutlass/triton_shipped | 0.8122 | 0.8475 | 0.8093 | 0.8377 | False | True |
| qwen35 | 3 | frost/cutlass | 1.3058 | 1.2516 | 1.2928 | 1.2298 | True | False |
| qwen35 | 3 | frost/cutedsl | 1.1465 | 1.1119 | 1.1413 | 1.1106 | True | False |
| qwen35 | 3 | cutlass/cutedsl | 0.8787 | 0.898 | 0.8664 | 0.8834 | False | True |
| qwen35 | 3 | cutlass/triton_shipped | 0.8567 | 0.8812 | 0.8529 | 0.8717 | False | True |
| qwen35 | 4 | frost/cutlass | 1.2317 | 1.1958 | 1.2217 | 1.1788 | True | False |
| qwen35 | 4 | frost/cutedsl | 1.1466 | 1.1181 | 1.1342 | 1.1095 | True | False |
| qwen35 | 4 | cutlass/cutedsl | 0.9236 | 0.9345 | 0.9106 | 0.9218 | False | True |
| qwen35 | 4 | cutlass/triton_shipped | 0.9314 | 0.9376 | 0.9239 | 0.9301 | False | True |
| qwen35 | 5 | frost/cutlass | 1.2385 | 1.2104 | 1.1202 | 1.1089 | True | False |
| qwen35 | 5 | frost/cutedsl | 1.1081 | 1.097 | 1.0458 | 1.0404 | False | False |
| qwen35 | 5 | cutlass/cutedsl | 0.9019 | 0.9113 | 0.8918 | 0.9044 | False | True |
| qwen35 | 5 | cutlass/triton_shipped | 0.8593 | 0.8747 | 0.8314 | 0.8538 | False | True |
| qwen35 | 6 | frost/cutlass | 1.1799 | 1.1538 | 1.1448 | 1.1248 | True | False |
| qwen35 | 6 | frost/cutedsl | 1.1388 | 1.12 | 1.0555 | 1.0469 | False | False |
| qwen35 | 6 | cutlass/cutedsl | 0.9615 | 0.9614 | 0.9202 | 0.9256 | False | False |
| qwen35 | 6 | cutlass/triton_shipped | 0.8985 | 0.9102 | 0.887 | 0.8979 | False | True |
| qwen35 | 8 | frost/cutlass | 1.0955 | 1.0856 | 1.0706 | 1.0638 | True | False |
| qwen35 | 8 | frost/cutedsl | 1.0959 | 1.0871 | 1.0639 | 1.0548 | True | False |
| qwen35 | 8 | cutlass/cutedsl | 1.0026 | 1.0045 | 0.98 | 0.9802 | False | False |
| qwen35 | 8 | cutlass/triton_shipped | 0.9816 | 0.985 | 0.9735 | 0.9754 | False | False |
| qwen35 | 16 | cutlass/cutedsl | 1.008 | 1.0086 | 1.0064 | 1.0065 | False | False |
| qwen35 | 16 | cutlass/triton_shipped | 0.9643 | 0.9664 | 0.9631 | 0.9649 | False | False |
| qwen35 | 32 | cutlass/cutedsl | 1.0237 | 1.0233 | 1.0223 | 1.0218 | False | False |
| qwen35 | 32 | cutlass/triton_shipped | 0.9747 | 0.9751 | 0.96 | 0.9617 | False | False |
| qwen35 | 64 | cutlass/cutedsl | 1.0255 | 1.0254 | 1.0232 | 1.023 | False | False |
| qwen35 | 64 | cutlass/triton_shipped | 0.9928 | 0.992 | 0.9838 | 0.9843 | False | False |
| qwen35 | 128 | cutlass/cutedsl | 1.0208 | 1.0203 | 1.0192 | 1.0186 | False | False |
| qwen35 | 128 | cutlass/triton_shipped | 0.9923 | 0.9924 | 0.9898 | 0.9894 | False | False |
| qwen35 | 256 | cutlass/cutedsl | 1.0171 | 1.0162 | 1.0147 | 1.0143 | False | False |
| qwen35 | 256 | cutlass/triton_shipped | 0.9934 | 0.9931 | 0.9905 | 0.9908 | False | False |
| qwen35 | 1024 | cutlass/cutedsl | 0.949 | 0.9495 | 0.9476 | 0.9489 | False | True |
| qwen35 | 1024 | cutlass/triton_shipped | 0.9483 | 0.9491 | 0.9473 | 0.9483 | False | True |
| qwen35 | 4096 | cutlass/cutedsl | 0.8753 | 0.8769 | 0.8672 | 0.8686 | False | True |
| qwen35 | 4096 | cutlass/triton_shipped | 0.9493 | 0.9494 | 0.9385 | 0.9392 | False | False |
| qwen35 | 8192 | cutlass/cutedsl | 0.8267 | 0.8281 | 0.8098 | 0.8143 | False | True |
| qwen35 | 8192 | cutlass/triton_shipped | 0.9601 | 0.9601 | 0.9524 | 0.9525 | False | False |

## Frost cutoff over CUTLASS (largest accepted T, contiguous from T=1)

| shape | cutoff |
|---|---|
| olmoe | 3 |
| qwen3 | 4 |
| qwen35 | 8 |

## Determinism (bitwise-identical replays)

| shape | tokens | arm | identical | max_abs_diff |
|---|---|---|---|---|
| olmoe | 2 | cutlass | 0/50 | 0.00390625 |
| olmoe | 3 | cutlass | 0/50 | 0.00390625 |
| olmoe | 4 | cutlass | 0/50 | 0.0078125 |
| olmoe | 5 | cutlass | 0/50 | 0.005859375 |
| olmoe | 6 | cutlass | 0/50 | 0.0078125 |
| olmoe | 8 | cutlass | 0/50 | 0.0048828125 |
| olmoe | 16 | cutlass | 0/50 | 0.0078125 |
| olmoe | 32 | cutlass | 0/50 | 0.005859375 |
| olmoe | 64 | cutlass | 0/50 | 0.0078125 |
| olmoe | 128 | cutlass | 0/50 | 0.0078125 |
| olmoe | 256 | cutlass | 0/50 | 0.0078125 |
| olmoe | 1024 | cutlass | 0/50 | 0.0078125 |
| olmoe | 4096 | cutlass | 0/50 | 0.0078125 |
| olmoe | 8192 | cutlass | 0/50 | 0.0078125 |
| qwen3 | 2 | cutlass | 0/50 | 0.00390625 |
| qwen3 | 3 | cutlass | 0/50 | 0.00390625 |
| qwen3 | 4 | cutlass | 0/50 | 0.00390625 |
| qwen3 | 5 | cutlass | 0/50 | 0.005859375 |
| qwen3 | 6 | cutlass | 0/50 | 0.00390625 |
| qwen3 | 8 | cutlass | 0/50 | 0.005859375 |
| qwen3 | 16 | cutlass | 0/50 | 0.00390625 |
| qwen3 | 32 | cutlass | 0/50 | 0.00390625 |
| qwen3 | 64 | cutlass | 0/50 | 0.005859375 |
| qwen3 | 128 | cutlass | 0/50 | 0.005859375 |
| qwen3 | 256 | cutlass | 0/50 | 0.0078125 |
| qwen3 | 1024 | cutlass | 0/50 | 0.0078125 |
| qwen3 | 4096 | cutlass | 0/50 | 0.01171875 |
| qwen3 | 8192 | cutlass | 0/50 | 0.0078125 |
| qwen35 | 1 | cutlass | 0/50 | 0.001953125 |
| qwen35 | 2 | cutlass | 0/50 | 0.0029296875 |
| qwen35 | 3 | cutlass | 0/50 | 0.00244140625 |
| qwen35 | 4 | cutlass | 0/50 | 0.00390625 |
| qwen35 | 5 | cutlass | 0/50 | 0.00390625 |
| qwen35 | 6 | cutlass | 0/50 | 0.00390625 |
| qwen35 | 8 | cutlass | 0/50 | 0.00390625 |
| qwen35 | 16 | cutlass | 0/50 | 0.00390625 |
| qwen35 | 32 | cutlass | 0/50 | 0.00390625 |
| qwen35 | 64 | cutlass | 0/50 | 0.00390625 |
| qwen35 | 128 | cutlass | 0/50 | 0.00390625 |
| qwen35 | 256 | cutlass | 0/50 | 0.005859375 |
| qwen35 | 1024 | cutlass | 0/50 | 0.0048828125 |
| qwen35 | 4096 | cutlass | 0/50 | 0.0078125 |
| qwen35 | 8192 | cutlass | 0/50 | 0.0078125 |

## Numerics (relative L2 against the FP32 reference; limit 0.02)

| shape | arm | tokens | rel_l2 | passed |
|---|---|---|---|---|
| olmoe | cutedsl | 5 | 0.002910073449753402 | True |
| olmoe | cutlass | 1024 | 0.0050247426233882295 | True |
| olmoe | frost | 1 | 0.0037718780578799966 | True |
| olmoe | triton_shipped | 3 | 0.0043702287277519875 | True |
| qwen3 | cutedsl | 6 | 0.0029235790344446515 | True |
| qwen3 | cutlass | 8192 | 0.005013418504366362 | True |
| qwen3 | frost | 2 | 0.003558023810344019 | True |
| qwen3 | triton_shipped | 6 | 0.004628580561105889 | True |
| qwen35 | cutedsl | 1 | 0.002992225979776554 | True |
| qwen35 | cutlass | 8192 | 0.005006421522844991 | True |
| qwen35 | frost | 1 | 0.0036841740556562623 | True |
| qwen35 | triton_shipped | 8 | 0.004415920578601861 | True |

## Frost tactics selected per T

| shape | tokens | winners |
|---|---|---|
| olmoe | 1 | ["('ffma', 2, 2)"] |
| olmoe | 2 | ["('ffma', 1, 1)"] |
| olmoe | 3 | ["('ffma', 1, 1)"] |
| olmoe | 4 | ["('ffma', 4, 1)"] |
| olmoe | 5 | ["('ffma', 4, 1)"] |
| olmoe | 6 | ["('ffma', 2, 1)"] |
| olmoe | 8 | ["('ffma', 4, 1)"] |
| olmoe | 16 | [] |
| olmoe | 32 | [] |
| olmoe | 64 | [] |
| olmoe | 128 | [] |
| olmoe | 256 | [] |
| olmoe | 1024 | [] |
| olmoe | 4096 | [] |
| olmoe | 8192 | [] |
| qwen3 | 1 | ["('ffma', 1, 2)"] |
| qwen3 | 2 | ["('ffma', 2, 1)"] |
| qwen3 | 3 | ["('ffma', 2, 1)"] |
| qwen3 | 4 | ["('ffma', 8, 1)"] |
| qwen3 | 5 | ["('ffma', 1, 1)"] |
| qwen3 | 6 | ["('ffma', 1, 1)"] |
| qwen3 | 8 | ["('ffma', 2, 1)"] |
| qwen3 | 16 | [] |
| qwen3 | 32 | [] |
| qwen3 | 64 | [] |
| qwen3 | 128 | [] |
| qwen3 | 256 | [] |
| qwen3 | 1024 | [] |
| qwen3 | 4096 | [] |
| qwen3 | 8192 | [] |
| qwen35 | 1 | ["('ffma', 1, 2)"] |
| qwen35 | 2 | ["('ffma', 1, 2)"] |
| qwen35 | 3 | ["('ffma', 2, 1)"] |
| qwen35 | 4 | ["('ffma', 4, 1)"] |
| qwen35 | 5 | ["('ffma', 2, 1)"] |
| qwen35 | 6 | ["('ffma', 2, 1)"] |
| qwen35 | 8 | ["('ffma', 4, 2)"] |
| qwen35 | 16 | [] |
| qwen35 | 32 | [] |
| qwen35 | 64 | [] |
| qwen35 | 128 | [] |
| qwen35 | 256 | [] |
| qwen35 | 1024 | [] |
| qwen35 | 4096 | [] |
| qwen35 | 8192 | [] |
