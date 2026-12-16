"""CPU tests for request plans, GSM8K scoring, autotune stores, GPU telemetry, staging
digests and the reduction on synthetic deployments."""

import hashlib
import json

from cross_hardware_validation.benchmarks.serving.common import digest, metrics, write

from . import tactics
from .prepare import QWEN35_SHAPE, file_digest, qwen35_shape
from .reduce import mcnemar, predicted, reduce
from .telemetry import parse, summary
from .workload import EXPERTS, MODELS, TIMED, agreement, cell, cells

ENV = "f0776d3d79955ffe"
CUTEDSL_OP = "CuteDslFusedMoE::run_moe_sm90::Swiglu"


def _entry(op, runner, tokens, tactic, hidden=2048):
    """A store entry as FlashInfer 0.7.6.post1 writes it."""
    fields = {"__tuple__": [op, runner,
                            {"__tuple__": [{"__tuple__": [tokens, hidden]},
                                           {"__tuple__": [tokens, 8]}]},
                            {"__tuple__": [{"__dtype__": "bfloat16"}]}]}
    key = str((op, runner, ((tokens, hidden), (tokens, 8)), ("torch.bfloat16",)))
    return key, dict(key=key, runner=runner, tactic=tactic, key_fields=fields,
                     profiling_policy=["l2_cache_policy", "hot"])


def _store(root, frost_t1, cute_64):
    entries = root / "v2" / ENV / "entries"
    entries.mkdir(parents=True)
    (root / "v2" / ENV / "manifest.json").write_text(json.dumps({"gpu": "H100"}))
    for op, runner, tokens, tactic in (
            ("moe_frost_low_latency", "FrostLowLatencyRunner", 1, frost_t1),
            (CUTEDSL_OP, "CuteDslFusedMoESm90Runner", 64, cute_64),
            (CUTEDSL_OP, "CuteDslFusedMoESm90Runner", 2048, [128, [1, 2], [3, 4]])):
        key, entry = _entry(op, runner, tokens, tactic)
        name = hashlib.sha256(key.encode()).hexdigest()[:24]
        (entries / f"{name}.json").write_text(json.dumps(entry))
    return root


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


def test_cells():
    assert cells("olmoe") == TIMED
    assert ("decode", 16) not in cells("qwen35") and ("decode", 8) in cells("qwen35")


def test_qwen35_pin_matches_phase3():
    from pathlib import Path

    spec = Path(__file__).parents[2] / "qwen35_validation/environment/checkpoint.json"
    spec = json.loads(spec.read_text())
    m = MODELS["qwen35"]
    assert (spec["repo"], spec["revision"]) == (m["repo"], m["revision"])


def test_store_entries_and_pinning(tmp_path):
    a = _store(tmp_path / "a", [0, 1], [64, [1, 1], [2, 2]])
    b = _store(tmp_path / "b", [2, 3], [64, [1, 1], [2, 2]])
    c = _store(tmp_path / "c", [2, 3], [128, [5, 5], [6, 6]])
    rows = tactics.entries(a)
    assert [(r["kind"], r["tokens"]) for r in rows] == [
        ("cutedsl", 64), ("cutedsl", 2048), ("frost", 1)]
    assert rows[2]["tactic"] == [0, 1] and rows[0]["profile"] == [[64, 2048], [64, 8]]
    chosen = {(r["kind"], r["tokens"]): r for r in tactics.build([a, b, c], tmp_path / "pin")}
    assert chosen["frost", 1]["tactic"] == [2, 3] and chosen["frost", 1]["votes"] == 2
    assert chosen["cutedsl", 64]["tactic"] == [64, [1, 1], [2, 2]]
    assert chosen["cutedsl", 2048]["alternatives"] == 1
    pinned = tmp_path / "pin"
    assert (pinned / "v2" / ENV / "manifest.json").exists()
    assert tactics.verify(pinned, b) == []
    problems = tactics.verify(pinned, a)
    assert len(problems) == 1 and problems[0].startswith("changed")
    # A tie goes to the earliest source.
    tie = {(r["kind"], r["tokens"]): r for r in tactics.build([a, b], tmp_path / "tie")}
    assert tie["frost", 1]["tactic"] == [0, 1]
    extra = tmp_path / "extra"
    tactics.snapshot(b, extra)
    key, entry = _entry("moe_frost_low_latency", "FrostLowLatencyRunner", 2, [9, 9])
    path = extra / "v2" / ENV / "entries" / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"
    path.write_text(json.dumps(entry))
    assert tactics.verify(pinned, extra) == [
        "tuned moe_frost_low_latency tokens=2 -> [9, 9]"]


def test_telemetry():
    line = "2026/12/15 22:42:26.500, 1980, 2619, 51, 352.13, 97, 0x0000000000000000"
    row = parse(line, offset=1.0)
    assert row["sm_mhz"] == 1980 and row["power_w"] == 352.13 and row["reasons"].startswith("0x")
    assert parse("garbage") is None
    assert parse(line.replace("352.13", "[N/A]"))["power_w"] is None
    t = row["t"]
    rows = [dict(row, t=t + i, sm_mhz=1980 - 10 * i, temp_c=50 + i,
                 reasons="0x0000000000000004" if i == 2 else row["reasons"]) for i in range(4)]
    s = summary(rows, t + 1, t + 2)
    assert s["samples"] == 2 and s["sm_mhz_min"] == 1960 and s["temp_c_max"] == 52
    assert s["reasons"] == ["0x0000000000000004"]
    assert summary(rows, t + 10, t + 11) == dict(samples=0)


def test_staging_digests(tmp_path):
    small = tmp_path / "config.json"
    small.write_bytes(b'{"a": 1}\n')
    blob = hashlib.sha1(b"blob 9\0" + small.read_bytes()).hexdigest()
    assert file_digest(small, dict(size=9, blob=blob)) is None
    assert "digest" in file_digest(small, dict(size=9, blob="0" * 40))
    assert "size" in file_digest(small, dict(size=10, blob=blob))
    sha = hashlib.sha256(small.read_bytes()).hexdigest()
    assert file_digest(small, dict(size=9, sha256=sha)) is None
    cfg = dict(text_config=dict(num_hidden_layers=40, hidden_size=2048, num_experts=256,
                                num_experts_per_tok=8, moe_intermediate_size=512,
                                shared_expert_intermediate_size=512))
    assert qwen35_shape(cfg) == QWEN35_SHAPE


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
                  torch_memory=dict(allocated=1, reserved=1, max_allocated=1, max_reserved=2**30),
                  jit=[], precompile={})
    table = [dict(kind="cutedsl", op=CUTEDSL_OP, tokens=64, tactic=[64, [1, 1], [2, 2]])]
    if arm == "frost":
        table.append(dict(kind="frost", op="moe_frost_low_latency", tokens=1, tactic=[2, 3]))
    write(root / "deployments" / f"{name}.json", dict(
        arm=arm, startup_s=60.0, graph_mode="FULL_AND_PIECEWISE", capture_sizes=[16, 8, 4, 2, 1],
        num_gpu_blocks=1000, block_size=16, kv_cache_tokens=16000, memory=dict(used_mib=60000),
        memory_end=dict(used_mib=60100), startup_status=status, status=status, timed_s=30.0,
        accuracy_s=5.0, tactics=table, pinned=None))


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
                trial = _trial(task, arm, step, name)
                trial["gpu"] = dict(samples=4, sm_mhz_median=1980, sm_mhz_min=1965,
                                    temp_c_max=55, power_w_mean=300.0, reasons=[])
                write(tmp_path / "raw" / f"{arm}_{family}_c{c}_{rep}.json.gz", trial)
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
    assert v["no_moe_jit_during_inference"] and "served_pinned_tactics" not in v
    t = summary["tactics"]
    assert t["frost_sets"] == 1 and t["cutedsl_sets"] == 1
    frost = next(r for r in t["deployments"] if r["arm"] == "frost")
    assert frost["frost"] == {"1": [2, 3]} and frost["itl_c1_ms"] < frost["itl_c2_ms"]
    gpu = summary["telemetry"]["1_frost"]
    assert gpu["sm_mhz_min"] == 1965 and gpu["trials"] == 3 * len(TIMED)
    assert json.loads((tmp_path / "summary.json").read_text())["verdict"] == v
    md = (tmp_path / "summary.md").read_text()
    assert "| 1_frost | False | 1: [2, 3] |" in md and "GPU, 0_stock" in md


def test_reduce_flags_jit(tmp_path):
    model = MODELS["olmoe"]
    write(tmp_path / "session.json", dict(model="olmoe", status="failed"))
    for name, arm in (("0_stock", "stock"), ("1_frost", "frost")):
        _deployment(tmp_path, name, arm, model["layers"], model["cutoff"])
    rec = json.loads((tmp_path / "deployments" / "1_frost.json").read_text())
    rec["status"]["jit"] = [dict(backend="CuTeDSL", event="JIT compilation", fn="wrapper",
                                 count=1)]
    rec.update(pinned="/out/pin", pinned_problems=["changed x"])
    write(tmp_path / "deployments" / "1_frost.json", rec)
    v = reduce(tmp_path)["verdict"]
    assert v["no_moe_jit_during_inference"] is False and v["served_pinned_tactics"] is False
    # A compile outside the MoE path is recorded against its trial but is not fatal.
    rec["status"]["jit"] = [dict(backend="Triton", event="kernel JIT compilation",
                                 fn="_fused_gdn_gated_rms_norm_kernel", count=1)]
    rec["pinned_problems"] = []
    write(tmp_path / "deployments" / "1_frost.json", rec)
    trial = _trial(cell("decode", 8, 0, Tokenizer(), smoke=True), "frost", 4.0, "1_frost")
    trial["jit"] = {"Triton/_fused_gdn_gated_rms_norm_kernel": 1}
    write(tmp_path / "raw" / "frost_decode_c8_0.json.gz", trial)
    s = reduce(tmp_path)
    assert s["verdict"]["no_moe_jit_during_inference"] and s["verdict"]["served_pinned_tactics"]
    assert [(j["family"], j["concurrency"]) for j in s["jit_trials"]] == [("decode", 8)]
    assert "Compiled during frost decode c8 rep 0" in (tmp_path / "summary.md").read_text()
