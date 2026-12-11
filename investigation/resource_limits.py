"""Read loaded-kernel resource ceilings and compiler layouts; not achieved occupancy."""

import bootstrap  # noqa: F401

# isort: split

import argparse
import ctypes
from pathlib import Path

import torch
import triton
from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights
from phasemoe.triton_backend import KernelConfig, _gate_up, prepare, project_gate_up

from common import Record, errors, setup
from diagnostic_kernels import launch_combine, launch_down, launch_split
from gpu_profile import compiled_record
from workloads import make_route


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    setup()
    record = Record(args.output, "driver_resource_ceilings_and_layouts", {})
    c, cfg = MoEConfig(), KernelConfig()
    weights = ExpertWeights.random(c, seed=1, device="cuda", dtype=torch.bfloat16)
    route = make_route(c, 8, "mix_32").to("cuda")
    x = torch.randn(8, c.hidden_size, generator=torch.Generator().manual_seed(2)).cuda().bfloat16()
    packed, ends = prepare(route, cfg)
    hidden = torch.empty((route.num_tokens * route.top_k, c.intermediate_size), device="cuda", dtype=x.dtype)
    capacity = triton.cdiv(hidden.shape[0], cfg.block_m) + c.num_experts - 1
    gate = _gate_up[(capacity, triton.cdiv(c.intermediate_size, cfg.block_n))](
        x, weights.gate, weights.up, packed.assignment_ids, packed.offsets, ends, hidden,
        c.hidden_size, c.intermediate_size, c.num_experts, c.top_k,
        triton.next_power_of_2(c.num_experts), cfg.block_m, cfg.block_n, cfg.block_k,
        num_warps=cfg.num_warps)
    check = errors(hidden, project_gate_up(x, weights, route, packed, ends, cfg))
    if not check["passed"]:
        raise RuntimeError("Gate/up diagnostic launch differs from original wrapper")
    projected, down = launch_down(hidden, weights, route, packed, ends, cfg)
    _, heavy = launch_down(hidden, weights, route, packed, ends, cfg, threshold=1)
    _, grouped = launch_combine(hidden, weights, projected, route, packed, cfg)
    _, hybrid = launch_combine(hidden, weights, projected, route, packed, cfg, threshold=1)
    _, fused = launch_combine(hidden, weights, projected, route, packed, cfg, threshold=1, all_fused=True)
    _, split = launch_split(hidden, weights, route, packed, cfg)
    torch.cuda.synchronize()
    driver = ctypes.CDLL("libcuda.so.1")
    occupancy = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor
    occupancy.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    occupancy.restype = ctypes.c_int
    props = torch.cuda.get_device_properties(0)
    for name, kernel in [("gate_up", gate), ("down_grouped", down), ("down_heavy", heavy),
                         ("combine_grouped", grouped), ("combine_hybrid", hybrid),
                         ("combine_fused", fused), ("gemv_split", split)]:
        row = compiled_record(kernel, args.output.parent / f"{name}.ptx")
        blocks = ctypes.c_int()
        threads = kernel.metadata.num_warps * props.warp_size
        code = occupancy(ctypes.byref(blocks), ctypes.c_void_p(kernel.function), threads, kernel.metadata.shared)
        if code:
            raise RuntimeError(f"CUDA occupancy API returned {code}")
        layout = args.output.parent / f"{name}.ttgir"
        layout.write_text(kernel.asm["ttgir"])
        row.update(name=name, threads_per_block=threads, driver_max_blocks_per_sm=blocks.value,
                   driver_theoretical_warp_occupancy_fraction=blocks.value * threads / props.max_threads_per_multi_processor,
                   layout_path=str(layout.resolve().relative_to(bootstrap.ROOT)),
                   scope="Resource ceiling for a loaded kernel with this dynamic shared memory; not measured active warps or grid utilization")
        record.data["rows"].append(row)
        print(name, blocks.value, row["driver_theoretical_warp_occupancy_fraction"], flush=True)
    record.data["gate_launch_check"] = check
    record.data["api_reference"] = "https://docs.nvidia.com/cuda/archive/13.5.0/cuda-driver-api/cuda_driver_api/group__CUDA__OCCUPANCY.html"
    record.finish()


if __name__ == "__main__":
    main()
