"""CPU tests for request plans, GSM8K scoring and the reduction on synthetic deployments."""

import json

from cross_hardware_validation.benchmarks.serving.common import digest, metrics, write

from .reduce import mcnemar, predicted, reduce
from .workload import EXPERTS, MODELS, TIMED, agreement, cell


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [len(w) for w in text.split()]


def test_plans():
    tok = Tokenizer()
    big = cell("prefill2k", 1, 0, tok)
    assert [len(r["tokens"]) for r in big["requests"]] == [2000] * 8
    assert len({tuple(r["tokens"]) for r in big["requests"]}) == 8
    assert {len(r["tokens"]) for r in cell("prefill1k", 8, 3, tok)["requests"]} == {1024}
    assert len(cell("decode", 1, 0, tok)["requests"]) == 16
    assert len(cell("long", 8, 0, tok)["requests"]) == 8
    assert len(cell("decode", 16, 0, tok, smoke=True)["requests"]) == 16
    assert {r["n"] for r in cell("decode", 1, 0, tok, smoke=True)["requests"]} == {32}
    assert len(agreement()["requests"]) == 32 and len(agreement(subset=True)["requests"]) == 8


def test_gsm8k_scoring():
    assert predicted("so $1,234 total.\n\\boxed{1,234}") == 1234.0
    assert predicted("The answer is 18.") == 18.0
    assert predicted("no number") is None
    assert mcnemar(0, 0) == 1.0
    assert abs(mcnemar(0, 5) - 0.0625) < 1e-12


def _trial(task, arm, step_ms, name):
    rows = []
    for r in task["requests"]:
        times = [5.0 + i * step_ms for i in range(r["n"])]
        rows.append(dict(id=r["id"], expected=r["n"], input_tokens=70, start_ms=0.0,
                         e2e_ms=times[-1] + 1, finish="length", error=None,
                         tokens=list(range(r["n"])), arrivals_ms=times, chunks=[1] * r["n"],
                         logprobs=[-0.1] * r["n"]))
    trial = dict(family=task["family"], concurrency=task["concurrency"],
                 repetition=task["repetition"], seconds=1.0 + len(rows) * step_ms,
                 request_digest=digest(task), requests=rows, variant=arm, deployment=name,
                 prompts=[digest(r.get("text") or r["tokens"]) for r in task["requests"]])
    trial["metrics"] = metrics(trial)
    return trial


def _deployment(root, name, arm, layers, cutoff):
    captured = []
    for t in (1, 2, 4, 8, 16):
        path = "frost" if arm == "frost" and t <= cutoff else "cutedsl"
        captured.append(dict(path=path, tokens=t, calls=2 * layers))
    status = dict(experts={EXPERTS[arm]: layers},
                  frost_max_tokens={str(cutoff): layers} if arm == "frost" else {},
                  frost_warm={"True": layers} if arm == "frost" else {}, captured=captured,
                  eager=[dict(path="cutedsl", tokens=70, calls=layers)],
                  torch_memory=dict(allocated=1, reserved=1, max_allocated=1, max_reserved=2**30))
    write(root / "deployments" / f"{name}.json", dict(
        arm=arm, startup_s=60.0, graph_mode="FULL_AND_PIECEWISE", capture_sizes=[16, 8, 4, 2, 1],
        num_gpu_blocks=1000, block_size=16, kv_cache_tokens=16000, memory=dict(used_mib=60000),
        memory_end=dict(used_mib=60100), startup_status=status, status=status, timed_s=30.0,
        accuracy_s=5.0))


def test_reduce(tmp_path):
    model = MODELS["olmoe"]
    write(tmp_path / "session.json", dict(model="olmoe", status="complete"))
    for name, arm in (("0_stock", "stock"), ("1_frost", "frost")):
        _deployment(tmp_path, name, arm, model["layers"], model["cutoff"])
    tok = Tokenizer()
    for rep in range(3):
        for family, c in TIMED:
            task = cell(family, c, rep, tok, smoke=True)
            for arm, name in (("stock", "0_stock"), ("frost", "1_frost")):
                faster = arm == "frost" and family == "decode" and c <= model["cutoff"]
                step = (4.0 if faster else 4.2) + 0.01 * rep
                write(tmp_path / "raw" / f"{arm}_{family}_c{c}_{rep}.json.gz",
                      _trial(task, arm, step, name))
    for arm in ("stock", "frost"):
        task = agreement(smoke=True)
        write(tmp_path / "accuracy" / f"{arm}_agree.json.gz", _trial(task, arm, 4.0, arm))
    summary = reduce(tmp_path)
    itl = {(r["family"], r["concurrency"]): r["ratio"] for r in summary["ratios"]
           if r["metric"] == "itl_p50_ms"}
    assert itl["decode", 1] > 1.04 and abs(itl["decode", 2] - 1) < 1e-9
    v = summary["verdict"]
    assert v["backend_and_graphs"] and v["decode_faster_at_cutoff"] and v["kv_cache_kept"]
    assert v["reproducible_within_deployment"] and summary["agreement"]["exact"] == 4
    assert summary["determinism"]["frost"]["cross_pairs"] == 0
    assert json.loads((tmp_path / "summary.json").read_text())["verdict"] == v
