## Read-bandwidth ceiling (GB/s)

| card | 25 MB | 50 MB | 75 MB | 100 MB | 200 MB | 400 MB | 800 MB |
|---|---|---|---|---|---|---|---|
| fi-large | 1772 | 2266 | 2492 | 2621 | 2856 | 2982 | 3049 |
| fi-small | 1813 | 2308 | 2534 | 2655 | 2866 | 2993 | 3058 |
| vllm-dsv3 | 1800 | 2291 | 2517 | 2646 | 2851 | 2982 | 3051 |
| vllm-mixtral | 1804 | 2311 | 2531 | 2666 | 2904 | 3044 | 3115 |
| vllm-olmoe | 1740 | 2245 | 2485 | 2603 | 2836 | 2977 | 3052 |
| vllm-qwen3 | 1813 | 2305 | 2524 | 2657 | 2856 | 2986 | 3054 |
| vllm-qwen35 | 1788 | 2284 | 2504 | 2637 | 2847 | 2977 | 3049 |

## Expert block, µs (median of group medians, cold L2)

| shape | tokens | active | router_us | default_us | best | best_us | fp8_us | floor_us | switch_gain | kernel_headroom | default_headroom | colonels_speedup_same_card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| olmoe | 1 | 8 | 12.83 | 53.01 | colonels | 45.34 | 46.8 | 38.67 | 0.1164 | 0.1147 | 0.2178 | 1.16 |
| olmoe | 2 | 14.8 | 12.8 | 85.74 | colonels | 72.25 | 64.56 | 65.66 | 0.1369 | 0.0776 | 0.2038 | 1.142 |
| olmoe | 4 | 27.6 | 12.67 | 142.27 | cutedsl_fused_finalize | 137.39 | 108.29 | 116.68 | 0.0315 | 0.1381 | 0.1652 | 1.085 |
| olmoe | 8 | 42 | 12.8 | 208.74 | colonels | 187.43 | 129.78 | 177.55 | 0.0962 | 0.0493 | 0.1408 | 1.117 |
| qwen3 | 1 | 8 | 12.77 | 41.5 | colonels | 34.66 | 38.88 | 29.91 | 0.1261 | 0.1002 | 0.2136 | 1.164 |
| qwen3 | 2 | 16 | 12.77 | 69.22 | colonels | 57.47 | 50.75 | 52.86 | 0.1432 | 0.0657 | 0.1995 | 1.167 |
| qwen3 | 4 | 30 | 12.45 | 116.38 | colonels | 99.4 | 77.04 | 99.11 | 0.1318 | 0.0026 | 0.1341 | 1.113 |
| qwen3 | 8 | 50.6 | 12.58 | 187.98 | triton_fc2 | 178.48 | 113.34 | 159.93 | 0.0474 | 0.0971 | 0.1399 | 0.93 |
| qwen35 | 1 | 8 | 12.48 | 36.1 | colonels | 28.94 | 37.23 | 22.03 | 0.1473 | 0.1667 | 0.2895 | 1.203 |
| qwen35 | 2 | 15.6 | 12.1 | 54.13 | colonels | 46.12 | 47.63 | 37.22 | 0.121 | 0.1529 | 0.2554 | 1.164 |
| qwen35 | 4 | 30.4 | 12.13 | 88.3 | colonels | 74.36 | 64.38 | 67.17 | 0.1389 | 0.0831 | 0.2104 | 1.142 |
| qwen35 | 8 | 58.4 | 12.48 | 154.9 | colonels | 140.18 | 101.41 | 123.41 | 0.0879 | 0.1099 | 0.1881 | 1.085 |
| mixtral | 1 | 2 | 12.29 | 247.44 | colonels | 231.02 | 148.37 | 226.18 | 0.0632 | 0.0199 | 0.0819 | 1.052 |
| mixtral | 2 | 3.2 | 11.36 | 371.87 | colonels | 337.12 | 207.47 | 361.88 | 0.0907 | -0.0711 | 0.0261 | 1.082 |
| mixtral | 4 | 5.8 | 11.52 | 711.97 | triton_fc2 | 689.02 | 372.16 | 655.91 | 0.0317 | 0.0473 | 0.0775 | 1.035 |
| mixtral | 8 | 7.8 | 11.39 | 935.6 | colonels | 892.92 | 487.63 | 882.09 | 0.0451 | 0.012 | 0.0565 | 1.064 |
| dsv3 | 1 | 8 | 12.86 | 262.45 | colonels | 235.83 | 147.17 | 230.97 | 0.0967 | 0.0195 | 0.1143 | 1.093 |
| dsv3 | 2 | 15.6 | 12.9 | 498.26 | colonels | 466.9 | 260.24 | 450.39 | 0.0614 | 0.0344 | 0.0936 | 1.077 |
| dsv3 | 4 | 30.4 | 12.96 | 951.76 | colonels | 894.41 | 488.32 | 877.68 | 0.0595 | 0.0184 | 0.0768 | 1.066 |
| dsv3 | 8 | 58.4 | 12.74 | 1769.47 | colonels | 1701.89 | 937.87 | 1686.07 | 0.0379 | 0.0092 | 0.0468 | 1.033 |

Gate (8% of router + expert block at T<=2) cleared by a new-kernel headroom: [('olmoe', 1), ('qwen3', 1), ('qwen35', 1), ('qwen35', 2)]; by switching to an existing backend: [('olmoe', 1, 'colonels'), ('olmoe', 2, 'colonels'), ('qwen3', 1, 'colonels'), ('qwen3', 2, 'colonels'), ('qwen35', 1, 'colonels'), ('qwen35', 2, 'colonels'), ('mixtral', 2, 'colonels'), ('dsv3', 1, 'colonels')]

## All backends per cell, µs

- olmoe T=1: colonels 45.34, fp8_triton 46.8, triton_tuned 52.1, triton_swapab 52.27, triton_fc2 52.37, triton_shipped 52.43, cutedsl@fi-new 52.59, cutedsl 53.01, cutedsl_fused_finalize 53.89, cutlass 64.58
- olmoe T=2: fp8_triton 64.56, colonels 72.25, cutedsl_fused_finalize 82.18, triton_tuned 82.48, cutedsl@fi-new 82.54, triton_swapab 82.56, triton_shipped 82.61, triton_fc2 82.85, cutedsl 85.74, cutlass 89.71
- olmoe T=4: fp8_triton 108.29, cutedsl_fused_finalize 137.39, cutedsl 142.27, cutlass 145.9, colonels 149.61, cutedsl@fi-new 162.27, triton_swapab 168.46, triton_fc2 168.64, triton_tuned 168.64, triton_shipped 169.02
- olmoe T=8: fp8_triton 129.78, colonels 187.43, triton_swapab 202.4, cutedsl_fused_finalize 202.66, cutlass 205.46, triton_fc2 205.9, triton_shipped 206.08, triton_tuned 206.19, cutedsl 208.74, cutedsl@fi-new 209.29
- qwen3 T=1: colonels 34.66, fp8_triton 38.88, cutedsl@fi-new 40.36, triton_tuned 40.46, triton_swapab 40.54, triton_fc2 40.7, triton_shipped 40.74, cutedsl 41.5, cutedsl_fused_finalize 41.74, cutlass 53.62
- qwen3 T=2: fp8_triton 50.75, colonels 57.47, cutedsl_fused_finalize 65.3, triton_fc2 66.06, triton_tuned 66.42, triton_swapab 66.43, triton_shipped 66.54, cutedsl@fi-new 67.06, cutedsl 69.22, cutlass 76.46
- qwen3 T=4: fp8_triton 77.04, colonels 99.4, cutedsl@fi-new 110.61, triton_shipped 111.26, triton_fc2 111.5, cutedsl_fused_finalize 111.57, triton_tuned 111.68, triton_swapab 114.22, cutedsl 116.38, cutlass 120.35
- qwen3 T=8: fp8_triton 113.34, triton_fc2 178.48, triton_shipped 179.44, triton_tuned 179.55, triton_swapab 179.65, cutedsl_fused_finalize 181.74, cutedsl@fi-new 186.93, cutlass 187.6, cutedsl 187.98, colonels 201.04
- qwen35 T=1: colonels 28.94, cutedsl@fi-new 34.8, triton_fc2 35.01, triton_shipped 35.47, triton_tuned 35.66, triton_swapab 35.68, cutedsl 36.1, cutedsl_fused_finalize 36.93, fp8_triton 37.23, cutlass 52.45
- qwen35 T=2: colonels 46.12, fp8_triton 47.63, cutedsl_fused_finalize 51.04, triton_fc2 52.8, triton_swapab 53.34, triton_tuned 53.5, triton_shipped 53.57, cutedsl@fi-new 53.69, cutedsl 54.13, cutlass 64.26
- qwen35 T=4: fp8_triton 64.38, colonels 74.36, cutedsl_fused_finalize 83.92, triton_shipped 84.9, cutedsl@fi-new 84.9, triton_tuned 84.99, triton_fc2 85.06, triton_swapab 85.07, cutedsl 88.3, cutlass 94.61
- qwen35 T=8: fp8_triton 101.41, colonels 140.18, cutedsl_fused_finalize 147.73, triton_fc2 148.35, triton_shipped 148.37, triton_tuned 148.5, cutedsl@fi-new 152.03, cutlass 152.77, cutedsl 154.9, triton_swapab 156.53
- mixtral T=1: fp8_triton 148.37, colonels 231.02, cutedsl@fi-new 243.04, triton_fc2 244.82, triton_swapab 245.07, triton_shipped 245.14, cutedsl_fused_finalize 245.2, triton_tuned 245.25, cutedsl 247.44, cutlass 253.71
- mixtral T=2: fp8_triton 207.47, colonels 337.12, triton_fc2 355.36, triton_swapab 356.02, triton_shipped 356.02, triton_tuned 356.06, cutedsl@fi-new 364.68, cutedsl_fused_finalize 368.34, cutedsl 371.87, cutlass 393.94
- mixtral T=4: fp8_triton 372.16, triton_fc2 689.02, triton_swapab 690.56, triton_shipped 690.96, triton_tuned 691.23, colonels 691.29, cutedsl_fused_finalize 707.39, cutedsl 711.97, cutedsl@fi-new 715.22, cutlass 720.35
- mixtral T=8: fp8_triton 487.63, colonels 892.92, triton_swapab 906.11, triton_fc2 920.93, triton_shipped 923.89, triton_tuned 924.74, cutlass 931.82, cutedsl_fused_finalize 932.58, cutedsl 935.6, cutedsl@fi-new 949.7
- dsv3 T=1: fp8_triton 147.17, colonels 235.83, cutedsl_fused_finalize 248.53, triton_swapab 249.55, triton_fc2 249.63, triton_tuned 250.1, triton_shipped 250.27, cutedsl@fi-new 257.67, cutlass 261.7, cutedsl 262.45
- dsv3 T=2: fp8_triton 260.24, colonels 466.9, triton_tuned 477.55, triton_swapab 477.78, triton_fc2 477.89, triton_shipped 477.9, cutedsl_fused_finalize 482.03, cutlass 491.65, cutedsl 498.26, cutedsl@fi-new 503.02
- dsv3 T=4: fp8_triton 488.32, colonels 894.41, cutlass 929.54, triton_swapab 931.34, triton_shipped 931.73, triton_fc2 931.87, triton_tuned 931.89, cutedsl_fused_finalize 936.14, cutedsl 951.76, cutedsl@fi-new 953.59
- dsv3 T=8: fp8_triton 937.87, colonels 1701.89, cutedsl_fused_finalize 1752.62, cutedsl@fi-new 1758.33, cutlass 1767.62, cutedsl 1769.47, triton_shipped 1829.22, triton_fc2 1829.25, triton_tuned 1829.49, triton_swapab 1850.64

## Timeline split (Nsight Systems, µs per replay)

| shape | arm | tokens | kernels | span_us | fc1_us | fc2_us | helpers_us | gaps_us |
|---|---|---|---|---|---|---|---|---|
| dsv3 | cutedsl | 1 | 4 | 251.31 | 157.28 | 80.74 | 44.18 | -30.88 |
| dsv3 | cutedsl_fused_finalize | 1 | 3 | 236.5 | 156.82 | 79.39 | 2.05 | -1.78 |
| dsv3 | cutlass | 1 | 5 | 247.39 | 154.58 | 81.6 | 10.96 | 0.24 |
| dsv3 | cutedsl | 2 | 4 | 480.26 | 310.3 | 154.08 | 56.48 | -40.08 |
| dsv3 | cutedsl_fused_finalize | 2 | 3 | 464.59 | 310.21 | 154.35 | 1.9 | -1.89 |
| dsv3 | cutlass | 2 | 5 | 473.41 | 304.69 | 157.7 | 10.86 | 0.22 |
| dsv3 | cutedsl | 8 | 4 | 1627.07 | 1078.78 | 530.35 | 161.12 | -143.76 |
| dsv3 | cutedsl_fused_finalize | 8 | 3 | 1609.6 | 1078.94 | 530.53 | 2.5 | -2.37 |
| dsv3 | cutlass | 8 | 5 | 1601.04 | 1048.11 | 540.91 | 11.68 | 0.32 |
| olmoe | cutedsl | 1 | 4 | 43.82 | 26.03 | 14.21 | 11.66 | -7.98 |
| olmoe | cutedsl_fused_finalize | 1 | 3 | 44.13 | 26.29 | 14.03 | 2.91 | 0.83 |
| olmoe | cutlass | 1 | 5 | 49.82 | 24.99 | 15.04 | 9.74 | 0.03 |
| olmoe | triton_shipped | 1 | 5 | 44.62 | 25.22 | 14.3 | 5.14 | -0.03 |
| olmoe | triton_swapab | 1 | 5 | 43.7 | 24.67 | 14.22 | 4.78 | 0.03 |
| olmoe | fp8_triton | 1 | 9 | 38.74 | 13.98 | 8.03 | 10.88 | 5.82 |
| olmoe | cutedsl | 2 | 4 | 70.75 | 42.88 | 23.87 | 17.58 | -13.55 |
| olmoe | cutedsl_fused_finalize | 2 | 3 | 67.42 | 42.74 | 23.97 | 2.61 | -1.86 |
| olmoe | cutlass | 2 | 5 | 76.26 | 41.36 | 25.9 | 7.9 | 1.02 |
| olmoe | triton_shipped | 2 | 5 | 76.66 | 46.14 | 25.6 | 5.09 | -0.22 |
| olmoe | triton_swapab | 2 | 5 | 76.54 | 46.61 | 24.9 | 5.23 | -0.06 |
| olmoe | fp8_triton | 2 | 9 | 51.62 | 22.24 | 12.7 | 11.02 | 5.76 |
| olmoe | cutedsl | 8 | 4 | 190.99 | 122.03 | 63.12 | 24.91 | -19.14 |
| olmoe | cutedsl_fused_finalize | 8 | 3 | 185.71 | 122.4 | 63.25 | 2.61 | -2.56 |
| olmoe | cutlass | 8 | 5 | 191.18 | 117.09 | 65.5 | 7.81 | 0.86 |
| olmoe | triton_shipped | 8 | 5 | 193.52 | 117.37 | 62.38 | 13.74 | 0.0 |
| olmoe | triton_swapab | 8 | 5 | 191.34 | 114.75 | 62.72 | 14.1 | -0.18 |
| olmoe | fp8_triton | 8 | 9 | 117.95 | 59.76 | 32.72 | 20.18 | 5.41 |
| qwen3 | cutedsl | 1 | 4 | 36.06 | 21.39 | 11.36 | 9.73 | -6.42 |
| qwen3 | cutedsl_fused_finalize | 1 | 3 | 36.35 | 22.03 | 11.1 | 2.48 | 0.67 |
| qwen3 | cutlass | 1 | 5 | 43.78 | 20.45 | 13.17 | 10.14 | -0.03 |
| qwen3 | triton_shipped | 1 | 5 | 37.22 | 20.54 | 11.81 | 4.94 | -0.03 |
| qwen3 | triton_swapab | 1 | 5 | 36.32 | 20.09 | 11.46 | 4.59 | 0.16 |
| qwen3 | fp8_triton | 1 | 9 | 34.88 | 11.55 | 6.82 | 10.82 | 5.7 |
| qwen3 | cutedsl | 2 | 4 | 61.78 | 37.31 | 20.42 | 14.8 | -10.64 |
| qwen3 | cutedsl_fused_finalize | 2 | 3 | 58.7 | 37.74 | 20.72 | 2.29 | -2.08 |
| qwen3 | cutlass | 2 | 5 | 68.96 | 35.87 | 23.82 | 8.37 | 0.91 |
| qwen3 | triton_shipped | 2 | 5 | 61.97 | 35.71 | 21.23 | 5.22 | -0.22 |
| qwen3 | triton_swapab | 2 | 5 | 63.31 | 36.32 | 21.82 | 5.25 | -0.05 |
| qwen3 | fp8_triton | 2 | 9 | 47.79 | 19.66 | 11.41 | 11.06 | 5.58 |
| qwen3 | cutedsl | 8 | 4 | 162.72 | 103.65 | 53.76 | 24.69 | -19.39 |
| qwen3 | cutedsl_fused_finalize | 8 | 3 | 156.86 | 103.31 | 53.28 | 2.78 | -2.5 |
| qwen3 | cutlass | 8 | 5 | 166.27 | 102.3 | 54.77 | 8.45 | 0.8 |
| qwen3 | triton_shipped | 8 | 6 | 160.48 | 98.13 | 52.74 | 9.68 | 0.1 |
| qwen3 | triton_swapab | 8 | 6 | 161.9 | 99.33 | 53.44 | 9.31 | -0.1 |
| qwen3 | fp8_triton | 8 | 10 | 101.1 | 51.55 | 28.48 | 15.5 | 5.57 |
| mixtral | cutedsl | 1 | 4 | 241.23 | 159.01 | 80.91 | 81.26 | -79.94 |
| mixtral | cutedsl_fused_finalize | 1 | 3 | 238.32 | 158.4 | 79.81 | 2.06 | -1.79 |
| mixtral | cutlass | 1 | 5 | 252.1 | 157.55 | 86.42 | 7.34 | 0.8 |
| mixtral | triton_shipped | 1 | 5 | 243.6 | 157.1 | 79.87 | 6.72 | 0.03 |
| mixtral | triton_swapab | 1 | 5 | 237.97 | 152.11 | 79.02 | 7.01 | -0.19 |
| mixtral | fp8_triton | 1 | 9 | 149.95 | 85.13 | 45.42 | 13.78 | 5.65 |
| mixtral | cutedsl | 2 | 4 | 370.72 | 241.94 | 125.23 | 65.89 | -62.42 |
| mixtral | cutedsl_fused_finalize | 2 | 3 | 365.57 | 241.78 | 123.76 | 2.05 | -1.95 |
| mixtral | cutlass | 2 | 6 | 377.46 | 234.83 | 126.72 | 15.5 | 0.48 |
| mixtral | triton_shipped | 2 | 5 | 358.72 | 229.12 | 119.97 | 9.84 | -0.22 |
| mixtral | triton_swapab | 2 | 5 | 354.32 | 223.26 | 121.2 | 9.98 | -0.05 |
| mixtral | fp8_triton | 2 | 9 | 214.67 | 128.37 | 63.82 | 16.94 | 5.54 |
| mixtral | cutedsl | 8 | 4 | 930.13 | 617.33 | 308.08 | 69.46 | -63.47 |
| mixtral | cutedsl_fused_finalize | 8 | 3 | 925.29 | 616.3 | 308.5 | 3.06 | -2.5 |
| mixtral | cutlass | 8 | 6 | 923.84 | 603.04 | 305.1 | 15.18 | 0.62 |
| mixtral | triton_shipped | 8 | 5 | 922.8 | 591.87 | 321.09 | 10.16 | -0.26 |
| mixtral | triton_swapab | 8 | 5 | 899.25 | 590.78 | 298.75 | 9.84 | -0.03 |
| mixtral | fp8_triton | 8 | 9 | 480.65 | 302.82 | 155.33 | 17.01 | 5.41 |
| qwen35 | cutedsl | 1 | 4 | 27.86 | 15.62 | 10.62 | 10.82 | -9.25 |
| qwen35 | cutedsl_fused_finalize | 1 | 3 | 27.68 | 15.95 | 8.45 | 2.43 | 0.88 |
| qwen35 | cutlass | 1 | 5 | 45.57 | 18.14 | 13.2 | 9.89 | 4.37 |
| qwen35 | triton_shipped | 1 | 5 | 29.38 | 16.38 | 8.34 | 4.58 | 0.13 |
| qwen35 | triton_swapab | 1 | 5 | 29.31 | 16.21 | 8.22 | 4.38 | 0.48 |
| qwen35 | fp8_triton | 1 | 9 | 30.94 | 9.09 | 5.38 | 10.61 | 5.82 |
| qwen35 | cutedsl | 2 | 4 | 44.72 | 26.72 | 14.29 | 11.57 | -7.89 |
| qwen35 | cutedsl_fused_finalize | 2 | 3 | 41.38 | 26.19 | 14.75 | 2.4 | -1.95 |
| qwen35 | cutlass | 2 | 5 | 55.46 | 26.43 | 18.34 | 9.74 | 0.78 |
| qwen35 | triton_shipped | 2 | 5 | 44.94 | 25.57 | 14.37 | 5.3 | -0.19 |
| qwen35 | triton_swapab | 2 | 5 | 44.34 | 25.23 | 14.32 | 4.83 | -0.03 |
| qwen35 | fp8_triton | 2 | 9 | 38.9 | 14.03 | 8.19 | 10.69 | 6.02 |
| qwen35 | cutedsl | 8 | 4 | 131.78 | 83.22 | 43.25 | 19.76 | -14.96 |
| qwen35 | cutedsl_fused_finalize | 8 | 3 | 126.98 | 83.34 | 43.68 | 2.88 | -2.78 |
| qwen35 | cutlass | 8 | 5 | 135.57 | 79.01 | 45.84 | 10.03 | 0.62 |
| qwen35 | triton_shipped | 8 | 5 | 135.5 | 84.03 | 45.73 | 5.81 | 0.0 |
| qwen35 | triton_swapab | 8 | 5 | 134.91 | 84.24 | 44.98 | 5.82 | -0.13 |
| qwen35 | fp8_triton | 8 | 9 | 89.3 | 45.46 | 26.24 | 11.9 | 5.47 |

## Nsight Compute, kernels over 3 µs

| shape | arm | idx | kernel | us | read_mb | tb_s | dram_pct | tensor_pct | long_sb_per_issue | grid |
|---|---|---|---|---|---|---|---|---|---|---|
| dsv3 | cutedsl | 0 | void moe::routingIndicesBlockKernel<moe::KernelP | 4.06 | 0.02 | 0.0 | 0.16 | 0.0 | 0.36 | 1.0 |
| dsv3 | cutedsl | 1 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 161.44 | 469.81 | 2.91 | 87.39 | 21.49 | 32.4 | 128.0 |
| dsv3 | cutedsl | 2 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 81.66 | 237.51 | 2.91 | 87.88 | 20.94 | 13.47 | 132.0 |
| dsv3 | cutedsl | 3 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 17.47 | 0.13 | 0.01 | 0.22 | 0.05 | 15.91 | 1.0 |
| dsv3 | cutedsl | 4 | void moe::routingIndicesBlockKernel<moe::KernelP | 4.32 | 0.02 | 0.0 | 0.15 | 0.0 | 0.65 | 1.0 |
| dsv3 | cutedsl | 5 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 313.22 | 939.77 | 3.0 | 90.11 | 21.34 | 17.06 | 132.0 |
| dsv3 | cutedsl | 6 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 157.86 | 476.26 | 3.02 | 90.6 | 21.29 | 13.48 | 132.0 |
| dsv3 | cutedsl | 7 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 17.54 | 0.25 | 0.01 | 0.42 | 0.05 | 16.33 | 2.0 |
| dsv3 | triton_shipped | 1 | fused_moe_kernel | 162.62 | 469.82 | 2.89 | 86.77 | 8.37 | 15.79 | 512.0 |
| dsv3 | triton_shipped | 2 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 3.39 | 0.07 | 0.02 | 0.66 | 1.25 | 2.87 | 8.0 |
| dsv3 | triton_shipped | 3 | fused_moe_kernel | 83.26 | 234.95 | 2.82 | 85.23 | 7.67 | 14.64 | 896.0 |
| dsv3 | triton_shipped | 4 | void moe::moe_sum_vec_kernel<c10::BFloat16, int, | 3.62 | 0.12 | 0.03 | 1.03 | 0.11 | 5.89 | 4.0 |
| dsv3 | triton_shipped | 6 | fused_moe_kernel | 315.78 | 939.65 | 2.98 | 89.05 | 8.22 | 16.72 | 1024.0 |
| dsv3 | triton_shipped | 7 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 3.46 | 0.14 | 0.04 | 1.22 | 1.26 | 2.8 | 16.0 |
| dsv3 | triton_shipped | 8 | fused_moe_kernel | 155.42 | 469.88 | 3.02 | 90.77 | 7.9 | 14.56 | 1792.0 |
| dsv3 | triton_shipped | 9 | void moe::moe_sum_vec_kernel<c10::BFloat16, int, | 3.39 | 0.24 | 0.07 | 2.1 | 0.13 | 6.5 | 7.0 |
| olmoe | cutedsl | 0 | void moe::routingIndicesBlockKernel<moe::KernelP | 4.0 | 0.02 | 0.01 | 0.15 | 0.0 | 0.54 | 1.0 |
| olmoe | cutedsl | 1 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 30.37 | 67.14 | 2.21 | 69.39 | 35.65 | 4.4 | 132.0 |
| olmoe | cutedsl | 2 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 17.44 | 35.71 | 2.05 | 64.12 | 32.32 | 8.93 | 132.0 |
| olmoe | cutedsl | 3 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 6.85 | 0.05 | 0.01 | 0.21 | 0.05 | 16.08 | 1.0 |
| olmoe | cutedsl | 4 | void moe::routingIndicesBlockKernel<moe::KernelP | 4.35 | 0.02 | 0.0 | 0.14 | 0.0 | 0.92 | 1.0 |
| olmoe | cutedsl | 5 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 47.94 | 117.49 | 2.45 | 76.04 | 41.55 | 8.81 | 132.0 |
| olmoe | cutedsl | 6 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 28.06 | 62.42 | 2.22 | 69.31 | 36.15 | 8.37 | 132.0 |
| olmoe | cutedsl | 7 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 6.72 | 0.08 | 0.01 | 0.37 | 0.04 | 16.39 | 2.0 |
| olmoe | triton_shipped | 1 | fused_moe_kernel | 28.42 | 67.13 | 2.36 | 73.96 | 6.97 | 9.1 | 256.0 |
| olmoe | triton_shipped | 2 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 3.26 | 0.04 | 0.01 | 0.38 | 0.63 | 3.35 | 8.0 |
| olmoe | triton_shipped | 3 | fused_moe_kernel | 16.38 | 33.59 | 2.05 | 63.97 | 6.07 | 7.79 | 256.0 |
| olmoe | triton_shipped | 4 | void moe::moe_sum_vec_kernel<c10::BFloat16, int, | 3.42 | 0.04 | 0.01 | 0.36 | 0.13 | 6.72 | 1.0 |
| olmoe | triton_shipped | 6 | fused_moe_kernel | 48.77 | 129.63 | 2.66 | 81.05 | 8.15 | 12.79 | 512.0 |
| olmoe | triton_shipped | 7 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 3.46 | 0.07 | 0.02 | 0.65 | 0.64 | 3.26 | 16.0 |
| olmoe | triton_shipped | 8 | fused_moe_kernel | 28.48 | 61.93 | 2.17 | 67.96 | 7.58 | 10.96 | 512.0 |
| olmoe | triton_shipped | 9 | void moe::moe_sum_vec_kernel<c10::BFloat16, int, | 3.65 | 0.07 | 0.02 | 0.61 | 0.14 | 5.93 | 2.0 |
| qwen3 | cutedsl | 0 | void moe::routingIndicesBlockKernel<moe::KernelP | 3.94 | 0.02 | 0.01 | 0.15 | 0.0 | 0.51 | 1.0 |
| qwen3 | cutedsl | 1 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 24.61 | 50.37 | 2.05 | 64.49 | 43.9 | 10.93 | 48.0 |
| qwen3 | cutedsl | 2 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 13.89 | 25.97 | 1.87 | 57.57 | 15.91 | 20.07 | 128.0 |
| qwen3 | cutedsl | 3 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 6.34 | 0.05 | 0.01 | 0.23 | 0.05 | 15.45 | 1.0 |
| qwen3 | cutedsl | 4 | void moe::routingIndicesBlockKernel<moe::KernelP | 4.38 | 0.02 | 0.0 | 0.13 | 0.0 | 0.92 | 1.0 |
| qwen3 | cutedsl | 5 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 40.32 | 100.7 | 2.5 | 77.12 | 18.88 | 7.4 | 132.0 |
| qwen3 | cutedsl | 6 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 22.85 | 51.93 | 2.27 | 71.5 | 17.66 | 12.02 | 132.0 |
| qwen3 | cutedsl | 7 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 7.04 | 0.08 | 0.01 | 0.35 | 0.04 | 16.83 | 2.0 |
| qwen3 | triton_shipped | 1 | fused_moe_kernel | 23.9 | 50.35 | 2.11 | 66.39 | 6.46 | 7.12 | 192.0 |
| qwen3 | triton_shipped | 2 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 3.39 | 0.03 | 0.01 | 0.3 | 0.44 | 2.61 | 8.0 |
| qwen3 | triton_shipped | 3 | fused_moe_kernel | 13.38 | 25.19 | 1.88 | 56.99 | 5.71 | 7.61 | 256.0 |
| qwen3 | triton_shipped | 4 | void moe::moe_sum_vec_kernel<c10::BFloat16, int, | 3.36 | 0.04 | 0.01 | 0.37 | 0.14 | 5.59 | 1.0 |
| qwen3 | triton_shipped | 6 | fused_moe_kernel | 39.46 | 100.69 | 2.55 | 78.32 | 7.37 | 15.09 | 384.0 |
| qwen3 | triton_shipped | 7 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 3.46 | 0.06 | 0.02 | 0.51 | 0.47 | 2.64 | 16.0 |
| qwen3 | triton_shipped | 8 | fused_moe_kernel | 24.93 | 50.38 | 2.02 | 63.76 | 6.79 | 10.69 | 512.0 |
| qwen3 | triton_shipped | 9 | void moe::moe_sum_vec_kernel<c10::BFloat16, int, | 3.55 | 0.07 | 0.02 | 0.63 | 0.12 | 5.68 | 2.0 |
| mixtral | cutedsl | 0 | void moe::routingIndicesBlockKernel<moe::KernelP | 4.13 | 0.02 | 0.0 | 0.14 | 0.0 | 0.79 | 1.0 |
| mixtral | cutedsl | 1 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 163.9 | 469.84 | 2.87 | 86.48 | 23.33 | 28.52 | 132.0 |
| mixtral | cutedsl | 2 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 82.18 | 239.81 | 2.92 | 88.1 | 21.11 | 14.04 | 128.0 |
| mixtral | cutedsl | 3 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 5.02 | 0.03 | 0.01 | 0.2 | 0.13 | 13.06 | 1.0 |
| mixtral | cutedsl | 4 | void moe::routingIndicesBlockKernel<moe::KernelP | 4.38 | 0.02 | 0.0 | 0.13 | 0.0 | 1.51 | 1.0 |
| mixtral | cutedsl | 5 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 245.06 | 704.77 | 2.88 | 86.69 | 21.16 | 16.6 | 132.0 |
| mixtral | cutedsl | 6 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 126.56 | 361.78 | 2.86 | 85.92 | 24.02 | 13.06 | 132.0 |
| mixtral | cutedsl | 7 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 5.34 | 0.05 | 0.01 | 0.28 | 0.14 | 14.14 | 2.0 |
| mixtral | triton_shipped | 1 | fused_moe_kernel | 159.65 | 469.82 | 2.94 | 88.36 | 7.87 | 18.64 | 896.0 |
| mixtral | triton_shipped | 2 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 5.34 | 0.12 | 0.02 | 0.69 | 3.43 | 3.84 | 2.0 |
| mixtral | triton_shipped | 3 | fused_moe_kernel | 82.53 | 234.96 | 2.85 | 85.94 | 7.7 | 3.22 | 128.0 |
| mixtral | triton_shipped | 5 | void moe::moe_align_block_size_small_batch_exper | 5.02 | 0.02 | 0.0 | 0.11 | 0.0 | 0.63 | 1.0 |
| mixtral | triton_shipped | 6 | fused_moe_kernel | 232.58 | 704.75 | 3.03 | 90.81 | 8.0 | 17.37 | 1792.0 |
| mixtral | triton_shipped | 7 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 5.41 | 0.24 | 0.04 | 1.32 | 3.41 | 3.59 | 4.0 |
| mixtral | triton_shipped | 8 | fused_moe_kernel | 123.68 | 352.48 | 2.85 | 85.71 | 8.0 | 5.22 | 256.0 |
| qwen35 | cutedsl | 0 | void moe::routingIndicesBlockKernel<moe::KernelP | 4.03 | 0.02 | 0.0 | 0.16 | 0.0 | 0.25 | 1.0 |
| qwen35 | cutedsl | 1 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 17.5 | 33.59 | 1.92 | 60.4 | 32.5 | 4.64 | 128.0 |
| qwen35 | cutedsl | 2 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 10.78 | 17.85 | 1.66 | 49.51 | 28.03 | 7.38 | 132.0 |
| qwen35 | cutedsl | 3 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 6.53 | 0.05 | 0.01 | 0.23 | 0.05 | 16.79 | 1.0 |
| qwen35 | cutedsl | 4 | void moe::routingIndicesBlockKernel<moe::KernelP | 4.1 | 0.02 | 0.0 | 0.15 | 0.0 | 0.51 | 1.0 |
| qwen35 | cutedsl | 5 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 29.5 | 67.14 | 2.28 | 70.77 | 28.26 | 14.67 | 96.0 |
| qwen35 | cutedsl | 6 | kernel_cutlass_kernel_flashinferfused_moecute_ds | 18.02 | 34.63 | 1.92 | 60.21 | 16.86 | 18.21 | 132.0 |
| qwen35 | cutedsl | 7 | void tensorrt_llm::moeUnpermuteKernel<__nv_bfloa | 6.78 | 0.08 | 0.01 | 0.36 | 0.04 | 16.56 | 2.0 |
| qwen35 | triton_shipped | 1 | fused_moe_kernel | 18.4 | 33.57 | 1.82 | 56.5 | 5.88 | 4.69 | 256.0 |
| qwen35 | triton_shipped | 2 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 3.23 | 0.03 | 0.01 | 0.23 | 0.31 | 2.95 | 8.0 |
| qwen35 | triton_shipped | 3 | fused_moe_kernel | 10.02 | 16.8 | 1.68 | 50.43 | 5.31 | 8.59 | 512.0 |
| qwen35 | triton_shipped | 4 | void moe::moe_sum_vec_kernel<c10::BFloat16, int, | 3.46 | 0.04 | 0.01 | 0.36 | 0.13 | 6.24 | 1.0 |
| qwen35 | triton_shipped | 6 | fused_moe_kernel | 29.02 | 67.13 | 2.31 | 72.06 | 6.75 | 9.69 | 512.0 |
| qwen35 | triton_shipped | 7 | void vllm::act_and_mul_kernel<c10::BFloat16, __n | 3.33 | 0.04 | 0.01 | 0.38 | 0.32 | 2.72 | 16.0 |
| qwen35 | triton_shipped | 8 | fused_moe_kernel | 16.03 | 33.58 | 2.09 | 64.72 | 6.26 | 18.35 | 1024.0 |
| qwen35 | triton_shipped | 9 | void moe::moe_sum_vec_kernel<c10::BFloat16, int, | 3.55 | 0.07 | 0.02 | 0.62 | 0.12 | 6.35 | 2.0 |
