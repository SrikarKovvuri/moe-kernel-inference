import bootstrap  # noqa: F401

# isort: split

import pytest
import torch
from phasemoe.config import MoEConfig
from phasemoe.reference import ExpertWeights, moe_oracle

from analytical import estimate
from common import errors, independent_reference, summary
from workloads import describe, make_route, real_routes


@pytest.mark.parametrize("tokens", [0, 1, 2, 8, 32, 1024])
@pytest.mark.parametrize("kind", ["uniform", "balanced", "skewed", "longtail", "active_8", "active_32"])
def test_route_contract_and_counts(tokens, kind):
    r = make_route(MoEConfig(), tokens, kind)
    counts = describe(r)
    assert counts["assignments"] == 8 * tokens
    assert len(counts["counts"]) == 64
    assert sum(counts["counts"]) == tokens * 8
    assert counts["singleton_assignment_fraction"] <= 1


def test_fixed_assignment_singleton_controls():
    expected = [0, 8, 16, 32, 48, 64]
    for replacements, singles in zip([0, 8, 16, 32, 48, 56], expected):
        r = make_route(MoEConfig(), 8, f"mix_{replacements}")
        assert describe(r)["singleton_experts"] == singles
        assert describe(r)["assignments"] == 64


def test_independent_oracle_against_token_loop_float64():
    c = MoEConfig(7, 11, 5, 3)
    r = make_route(c, 5, "uniform")
    w = ExpertWeights.random(c, seed=11)
    x = torch.randn(5, 7, generator=torch.Generator().manual_seed(12))
    expected = moe_oracle(x, w, r)
    actual = independent_reference(x, w, r, double=True)
    torch.testing.assert_close(actual.float(), expected, atol=1e-6, rtol=1e-5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_autocast = independent_reference(x, w, r, double=True)
    assert torch.equal(actual, under_autocast)


def test_real_trace_provenance_and_contract():
    traces = list(real_routes())
    assert len(traces) == 6
    for _, r, provenance in traces:
        assert r.num_experts == 64 and r.top_k == 8
        assert provenance["layer"] == 0 and provenance["phase"] == "prefill"


def test_metrics_detect_errors():
    assert errors(torch.zeros(3), torch.zeros(3))["passed"]
    assert not errors(torch.tensor([float("nan")]), torch.zeros(1))["passed"]
    assert not errors(torch.ones(3), torch.zeros(3))["passed"]
    assert summary([1, 2, 3])["stddev_ms"] == 1


def test_analytical_singleton_and_heavy_extremes():
    singles = estimate([1] * 64, tokens=8)
    assert singles["down_weight_matrix_bytes"] == 4 * 1024**2
    assert singles["hybrid_projected_write_read_saved_bytes"] == 64 * 8192
    assert singles["grouped_down_logical_weight_bytes"] == singles["fused_down_logical_weight_bytes"]
    heavy = estimate([64] * 64, tokens=512)
    assert heavy["fused_down_logical_weight_bytes"] == 16 * heavy["grouped_down_logical_weight_bytes"]
    assert heavy["hybrid_down_logical_weight_bytes"] == heavy["grouped_down_logical_weight_bytes"]
    assert heavy["hybrid_projected_write_read_saved_bytes"] == 0
