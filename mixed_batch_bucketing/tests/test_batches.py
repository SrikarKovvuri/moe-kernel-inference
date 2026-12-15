import pytest
import torch

from batches import SYNTHETIC, Workload, buckets, oracle, pack_batch, synthetic_route, workloads


@pytest.mark.parametrize("name,tokens,active", [("requested", 8, 30), ("wider", 32, 42), ("homogeneous", 8, 32)])
def test_synthetic_realizes_histogram_and_unique_top8(name, tokens, active):
    case = Workload(name, synthetic_route(SYNTHETIC[name], 17), {})
    assert tuple(case.route.expert_ids.shape) == (tokens, 8)
    assert all(len(set(row)) == 8 for row in case.route.expert_ids.tolist())
    assert {m: len(experts) for m, experts in buckets(case.counts).items()} == SYNTHETIC[name]
    assert sum(count > 0 for count in case.counts) == active


def test_replays_all_six_captures_without_resampling():
    real = workloads()[3:]
    assert len(real) == 6
    for case in real:
        trace = case.provenance["capture"]
        assert trace["phase"] == "prefill" and trace["layer"] == 0
        assert case.route.top_k == 8 and sum(case.counts) == trace["context_tokens"] * 8
        assert case.describe()["nonempty_buckets"] == len(buckets(case.counts))


def test_original_order_oracle_and_packed_output_roundtrip():
    case = Workload("test", synthetic_route(SYNTHETIC["requested"], 17), {})
    weights = torch.randn(64, 5, 7, generator=torch.Generator().manual_seed(123)).bfloat16()
    batch = pack_batch(case, weights, 11)
    expected = oracle(batch)
    literal = torch.stack([row.float() @ weights[e].float() for row, e in zip(batch.original_hidden, batch.original_ids)])
    torch.testing.assert_close(expected, literal)
    problem = batch.problem
    for e, count in enumerate(problem.counts_cpu):
        if count:
            start, stop = problem.offsets[e:e + 2].tolist()
            problem.out[start:stop] = (problem.hidden[start:stop].float() @ weights[e].float()).bfloat16()
    torch.testing.assert_close(batch.assignment_output().float(), expected, rtol=.005, atol=.005)
    assert not torch.allclose(problem.out.float(), expected, rtol=.005, atol=.005)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="local CUDA kernel test")
def test_mixed_schedules_use_global_rows_across_different_tiles():
    import mixed_setup
    from launches import CONFIGS, LaunchBook, correct, shape_key

    mixed_setup.setup()
    case = Workload("test", synthetic_route(SYNTHETIC["requested"], 17), {})
    weights = torch.randn(64, 37, 53, generator=torch.Generator().manual_seed(123)).to("cuda", torch.bfloat16)
    batch = pack_batch(case, weights, 11)
    book = LaunchBook(batch.problem)
    book.verify_layout()
    choices = {shape_key(m, len(ids)): len(CONFIGS) - 1 - i for i, (m, ids) in enumerate(book.groups.items())}
    plans = book.selections(0, choices)
    expected = oracle(batch)
    for label, items in plans.items():
        assert len(items) == (1 if label == "A" else 4)
        assert correct(batch, book.plan(items), expected)["passed"]
