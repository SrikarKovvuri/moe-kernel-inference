import context  # noqa: F401

# isort: split

import pytest
import torch

from problem import from_counts, homogeneous, reference, weights_for, workload_grid


def test_requested_grid_and_fixed_assignment_controls():
    grid = workload_grid()
    assert len(grid) == 30
    assert {(m, e) for m in (1, 2, 4, 8, 16, 32, 64) for e in (1, 8, 32, 64)} <= set(grid)
    assert {(m, 64 // m) for m in (1, 2, 4, 8, 16)} <= set(grid)


@pytest.mark.parametrize("m,active", [(1, 1), (2, 16), (4, 8), (16, 64)])
def test_library_views_share_storage_and_expert_mapping(m, active):
    w = weights_for(i=7, h=11, device="cpu")
    p = homogeneous(m, active, seed=22, weights=w)
    expected = reference(p, double=True)
    viewed = torch.bmm(p.hidden.view(active, m, 7).double(),
                       w[p.active_start:p.active_start + active].double()).view(-1, 11)
    torch.testing.assert_close(viewed, expected)
    assert p.out.untyped_storage().data_ptr() == p.storage.untyped_storage().data_ptr()
    assert p.description()["assignments"] == m * active
    assert set(p.expert_ids.tolist()) == set(range(p.active_start, p.active_start + active))


def test_schedule_covers_only_valid_rows_in_each_weight_group():
    counts = [0] * 64
    counts[2], counts[17], counts[63] = 1, 19, 7
    p = from_counts(counts, seed=0, weights=weights_for(i=7, h=11, device="cpu"))
    visited = []
    for expert, start, stop in p.schedule(16).tolist():
        rows = list(range(start, min(start + 16, stop)))
        assert all(int(p.offsets[expert]) <= r < int(p.offsets[expert + 1]) for r in rows)
        visited.extend(rows)
    assert sorted(visited) == list(range(sum(counts)))
    subset = p.schedule(16, experts=[17])
    assert len(subset) == 2 and subset[:, 0].tolist() == [17, 17]


def test_independent_oracle_ignores_caller_autocast():
    p = homogeneous(2, 8, seed=11, weights=weights_for(i=7, h=11, device="cpu"))
    expected = reference(p)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = reference(p)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_empty_and_invalid_counts():
    w = weights_for(i=7, h=11, device="cpu")
    p = from_counts([0] * 64, seed=0, weights=w)
    assert reference(p).shape == (0, 11)
    assert p.schedule(16).shape == (0, 3)
    with pytest.raises(ValueError):
        from_counts([-1] + [0] * 63, seed=0, weights=w)

