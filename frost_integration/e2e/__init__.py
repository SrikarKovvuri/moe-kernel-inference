"""End-to-end comparison of the default MoE backend (CuTeDSL) and `flashinfer_frost`.

Each model runs in fresh vLLM deployments on one H100, alternating the two arms across
repetitions as in Srikar's serving protocol (cross_hardware_validation/benchmarks/serving),
whose request bank, streaming metrics and schedule are reused unchanged.
"""
