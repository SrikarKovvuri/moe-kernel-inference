import copy

import pytest

from analysis_core import BASELINES, evaluate


def observations():
    rows = []
    for seed in (0, 11, 22):
        clocks = {name: {clock: {"median_ms": .100} for clock in ("event", "wall")}
                  for name in (*BASELINES, "fixed_dot")}
        rows.append({"seed": seed, "tokens_per_expert": 2, "active_experts": 8,
                     "distinct_down_weight_bytes": 8 * 4 * 2**20, "best_specialized_family": "fixed_dot",
                     "graph": {"strategies": copy.deepcopy(clocks)},
                     "eager": {"strategies": copy.deepcopy(clocks)}})
    return rows


def test_one_faster_library_control_disqualifies_weak_baseline_claim():
    rows = observations()
    for row in rows:
        row["graph"]["strategies"]["fixed_dot"]["event"]["median_ms"] = .070
        row["graph"]["strategies"]["library_bmm"]["event"]["median_ms"] = .060
    assert not evaluate(rows)["dispatch_eligible"]


def test_graph_win_does_not_imply_eager_win():
    rows = observations()
    for row in rows:
        row["graph"]["strategies"]["fixed_dot"]["event"]["median_ms"] = .090
    result = evaluate(rows)
    assert result["graph_win"] and result["dispatch_eligible"] and not result["eager_win"]


def test_a_single_bad_seed_blocks_a_repeatability_claim():
    rows = observations()
    for row in rows[:2]:
        row["graph"]["strategies"]["fixed_dot"]["event"]["median_ms"] = .010
    assert not evaluate(rows)["dispatch_eligible"]


def test_eager_event_improvement_alone_does_not_pass_wall_requirement():
    rows = observations()
    for row in rows:
        row["eager"]["strategies"]["fixed_dot"]["event"]["median_ms"] = .050
    assert not evaluate(rows)["eager_win"]
    for row in rows:
        row["eager"]["strategies"]["fixed_dot"]["wall"]["median_ms"] = .090
    assert evaluate(rows)["eager_win"]


def test_duplicate_seed_is_not_independent_confirmation():
    rows = observations()
    rows[2]["seed"] = 11
    with pytest.raises(ValueError, match="independent"):
        evaluate(rows)
