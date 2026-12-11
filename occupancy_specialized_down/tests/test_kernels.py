import context

# isort: split

import pytest
import torch

from problem import check, from_counts, homogeneous, reference, weights_for

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


@pytest.fixture(scope="module", params=[(37, 53), (1024, 2048)])
def weights(request):
    context.configure()
    return weights_for(i=request.param[0], h=request.param[1])


@pytest.mark.parametrize("m,active", [(1, 1), (1, 64), (2, 8), (4, 16), (8, 8), (16, 4), (32, 1), (64, 8)])
def test_families_have_correct_rows_experts_rounding_and_guards(weights, m, active):
    from kernels import HISTORICAL_CONFIG, prepare_function

    p = homogeneous(m, active, seed=22, weights=weights, scale=4)
    expected = reference(p)
    choices = {"historical": HISTORICAL_CONFIG, "scheduled_dot": HISTORICAL_CONFIG,
               "fixed_dot": HISTORICAL_CONFIG, "library_bmm": None, "original_gemv_top1": None,
               "independent_simt": {"rm": 1, "bn": 32, "bk": 64, "warps": 4, "stages": 3},
               "shared_simt": {"rm": min(m, 4), "bn": 32, "bk": 64, "warps": 4, "stages": 3}}
    for family, cfg in choices.items():
        metrics = check(p, prepare_function(p, family, cfg), expected, repeats=3)
        assert metrics["passed"], (family, m, active, metrics)


def test_noncontiguous_experts_and_empty_grouped(weights):
    from kernels import HISTORICAL_CONFIG, prepare_function

    for counts in ([4 if e in (2, 17, 63) else 0 for e in range(64)], [0] * 64):
        p = from_counts(counts, seed=11, weights=weights, m=4)
        expected = reference(p)
        families = ("historical", "scheduled_dot", "fixed_dot") if p.active else ("historical", "scheduled_dot")
        for family in families:
            assert check(p, prepare_function(p, family, HISTORICAL_CONFIG), expected)["passed"]
