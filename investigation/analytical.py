"""Source-level operation/traffic model, explicitly not hardware counters."""

import math


def estimate(counts, *, tokens, h=2048, i=1024, block_m=16, block_n=64, combine_n=32,
             top_k=8, element_bytes=2, threshold=1):
    assignments = sum(counts)
    if assignments != tokens * top_k:
        raise ValueError("Counts must conserve token assignments")
    tiles = sum(math.ceil(m / block_m) for m in counts)
    heavy_tiles = sum(math.ceil(m / block_m) for m in counts if m > threshold)
    light_assignments = sum(m for m in counts if 0 < m <= threshold)
    matrix = h * i * element_bytes
    output_rows = assignments * h * element_bytes
    grouped_hidden_reads = assignments * i * element_bytes * math.ceil(h / block_n)
    gemv_hidden_reads = assignments * i * element_bytes * math.ceil(h / combine_n)
    values = {
        "assignments": assignments, "active_experts": sum(m > 0 for m in counts),
        "light_assignments": light_assignments, "grouped_m_tiles": tiles,
        "heavy_m_tiles": heavy_tiles,
        "launched_row_capacity": math.ceil(assignments / block_m) + len(counts) - 1,
        "down_weight_matrix_bytes": matrix, "down_useful_flops": 2 * assignments * h * i,
        "gate_up_useful_flops": 4 * assignments * h * i,
        "expert_mlp_useful_flops": 6 * assignments * h * i,
        "grouped_down_nominal_padded_flops": 2 * tiles * block_m * h * i,
        "grouped_row_utilization": assignments / (tiles * block_m) if tiles else 0,
        "grouped_down_logical_weight_bytes": tiles * matrix,
        "fused_down_logical_weight_bytes": assignments * matrix,
        "hybrid_down_logical_weight_bytes": (heavy_tiles + light_assignments) * matrix,
        "common_gate_up_logical_weight_bytes": 2 * tiles * matrix,
        "common_gate_up_logical_input_read_bytes": assignments * h * element_bytes * math.ceil(i / block_n),
        "common_hidden_write_bytes": assignments * i * element_bytes,
        "grouped_down_logical_hidden_read_bytes": grouped_hidden_reads,
        "fused_down_logical_hidden_read_bytes": gemv_hidden_reads,
        "projected_buffer_bytes_grouped_and_hybrid": output_rows,
        "projected_buffer_bytes_fused": 0,
        "grouped_projected_write_read_bytes": 2 * output_rows,
        "hybrid_projected_write_read_saved_bytes": 2 * light_assignments * h * element_bytes,
        "fused_projected_write_read_saved_bytes": 2 * output_rows,
        "final_output_bytes": tokens * h * element_bytes,
        "method": "Analytical source-level loads assuming no cross-program cache reuse; not DRAM transactions",
    }
    for strategy in ("grouped", "hybrid", "fused"):
        weight_bytes = values[strategy + "_down_logical_weight_bytes"]
        if strategy == "grouped":
            hidden_bytes, projected_bytes = grouped_hidden_reads, 2 * output_rows
        elif strategy == "fused":
            hidden_bytes, projected_bytes = gemv_hidden_reads, 0
        else:
            hidden_bytes = ((assignments - light_assignments) * i * element_bytes * math.ceil(h / block_n)
                            + light_assignments * i * element_bytes * math.ceil(h / combine_n))
            projected_bytes = 2 * (assignments - light_assignments) * h * element_bytes
        total = weight_bytes + hidden_bytes + projected_bytes + tokens * h * element_bytes
        values[strategy + "_down_combine_logical_bytes"] = total
        values[strategy + "_down_combine_logical_intensity_flops_per_byte"] = values["down_useful_flops"] / total if total else 0
        full_bytes = (total + values["common_gate_up_logical_weight_bytes"]
                      + values["common_gate_up_logical_input_read_bytes"] + values["common_hidden_write_bytes"])
        values[strategy + "_expert_mlp_logical_bytes"] = full_bytes
        values[strategy + "_expert_mlp_logical_intensity_flops_per_byte"] = values["expert_mlp_useful_flops"] / full_bytes if full_bytes else 0
    return values
