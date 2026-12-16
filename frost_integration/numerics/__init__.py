"""Where the e2e1 Qwen3-30B-A3B greedy divergence comes from.

In e2e1's agreement check, prompt agree-0 split at output token 53: stock (CuTeDSL)
picked token 7046 at p=0.561 and flashinfer_frost picked 678 at p=0.952, after 53
identical tokens. This package replays that decode through one H100 to separate three
explanations: the FlashInfer layout patch, a bug in Frost or the vLLM wrapper, or
ordinary rounding differences between kernels. See run.py for the phases.
"""
