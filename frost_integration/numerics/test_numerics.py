"""CPU tests: weight layouts, the reference, plans, the worker extension and per-layer
comparison against stand-in vLLM and FlashInfer modules, and the reduction."""

import contextlib
import importlib
import math
import sys
import types

import pytest
import torch

from frost_integration.numerics import analysis
from frost_integration.numerics.config import (
    GROUP,
    HISTORY,
    VARIANTS,
    expected_paths,
    sweeps,
    use_frost,
)
from frost_integration.numerics.kernels import deinterleave, interleave, reference

E, I, H, K, VOCAB = 4, 2 * GROUP, 16, 2, 96  # noqa: E741  (I is the intermediate size)
BF16 = torch.bfloat16


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    w13 = (torch.randn(E, 2 * I, H, generator=g) / 4).to(BF16)
    w2 = (torch.randn(E, H, I, generator=g) / 8).to(BF16)
    return w13, w2


def test_deinterleave_inverts_cutedsl_layout():
    w13, _ = _weights()
    up, gate = deinterleave(interleave(w13))
    assert torch.equal(gate, w13[:, :I]) and torch.equal(up, w13[:, I:])
    try:
        from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
            interleave_w13_up_gate_for_flashinfer_cutedsl_sm90 as vllm_interleave,
        )
    except ImportError:
        return
    assert torch.equal(vllm_interleave(w13), interleave(w13))


def test_reference_matches_a_loop():
    w13, w2 = _weights(1)
    gate, up = w13[:, :I], w13[:, I:]
    g = torch.Generator().manual_seed(2)
    x = torch.randn(5, H, generator=g).to(BF16)
    ids = torch.randint(0, E, (5, K), generator=g)
    w = torch.rand(5, K, generator=g)
    out, each = reference(x, ids, w, up, gate, w2, per_expert=True)
    for n in range(5):
        total = torch.zeros(H, dtype=torch.float64)
        for k in range(K):
            e = int(ids[n, k])
            h = x[n].double()
            y = w2[e].double() @ (torch.nn.functional.silu(gate[e].double() @ h)
                                  * (up[e].double() @ h))
            assert torch.allclose(each[n, k], y)
            total += w[n, k].double() * y
        assert torch.allclose(out[n], total)


def test_plans_and_sweeps():
    assert use_frost({}, 5, 3) and not use_frost(dict(frost=False), 5, 3)
    assert use_frost(dict(steps=[53], layers=[7]), 53, 7)
    assert not use_frost(dict(steps=[53], layers=[7]), 53, 6)
    assert not use_frost(dict(steps=[]), 1, 0)
    names = [n for n, _ in sweeps()]
    assert len(names) == len(set(names)) == 2 * 48 + 2 * len(HISTORY)
    plans = dict(sweeps())
    assert plans["history_0_frost"]["steps"] == VARIANTS["frost_at_split"]["steps"]
    assert plans["history_52_cute"]["steps"] == VARIANTS["frost_before_split"]["steps"]


# Stand-in vLLM and FlashInfer --------------------------------------------------------


def _frost_math(x, ids, w, up, gate, down, tactic):
    """Frost-like: float32 with the SwiGLU product rounded to BF16 (FP16 for the Tensor
    Core tactic), so it differs slightly from the CuTe-DSL stand-in."""
    out = torch.zeros(x.shape[0], H)
    for n in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e, h = int(ids[n, k]), x[n].float()
            act = torch.nn.functional.silu(gate[e].float() @ h) * (up[e].float() @ h)
            act = act.to(torch.float16 if tactic[0] == "warp_mma" else BF16).float()
            out[n] += float(w[n, k]) * (down[e].float() @ act)
    return out.to(BF16)


@pytest.fixture
def fakes(monkeypatch):
    state = dict(tuning=False)

    class Pack:
        def __init__(self, x, scale, ids, w, output=None):
            self.x, self.ids, self.w = x, ids, w

    class WeightPack:
        def __init__(self):
            self.views = {}

        def prepare_for(self, key, view):
            self.views[key] = view

    class FrostConfig:
        @staticmethod
        def prepare_bf16_weights(w1, w2, activation=None, gated_weight_group_size=None):
            return {"w1_weight": w1.clone(), "w2_weight": w2.clone()}

    class Runner:
        backend_key = "frost_low_latency"

        def pack_inputs(self, act, pack):
            return act, pack.views["frost_low_latency"]

        def launch_kwargs_for(self, inputs):
            return {}

        def get_valid_tactics(self, inputs, profile):
            fma = [("ffma", 1, 1), ("ffma", 2, 1)]
            if inputs[1].get("gated_weight_group_size"):
                return fma
            return [*fma, ("warp_mma", 2, 2, 128)]

        def forward(self, inputs, tactic=-1, **kwargs):
            act, view = inputs
            w1 = view["w1_weight"]
            if view.get("gated_weight_group_size"):
                up, gate = deinterleave(w1)
            else:
                up, gate = w1[:, :I], w1[:, I:]
            return _frost_math(act.x, act.ids, act.w, up, gate, view["w2_weight"], tactic)

    class Layer:
        def __init__(self):
            self.runners, self._winners = [Runner()], {}

        def __call__(self, act, pack):
            key = (act.x.shape[0], "precomputed", (0,))
            if key not in self._winners:
                canonical = not pack.views["frost_low_latency"].get("gated_weight_group_size")
                tensor_core = state["tuning"] and canonical
                tactic = ("warp_mma", 2, 2, 128) if tensor_core else ("ffma", 2, 1)
                self._winners[key] = (self.runners[0], tactic)
            runner, tactic = self._winners[key]
            return runner.forward(runner.pack_inputs(act, pack), tactic)

    class Path:
        def __init__(self, moe_config, max_tokens):
            self.moe_config, self.max_tokens, self.is_warm = moe_config, max_tokens, True
            self._layer = self._moe_layer()

        def handles(self, tokens):
            return 0 < tokens <= self.max_tokens

        def _moe_layer(self):
            return Layer()

    class Cute:
        def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                  global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
                  expert_tokens_meta, apply_router_weight_on_input):
            up, gate = deinterleave(w1)
            output.copy_(reference(hidden_states, topk_ids, topk_weights, up, gate, w2).to(BF16))

    class FrostExperts(Cute):
        def __init__(self):
            self.frost = Path("config", 2)

        def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                  global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
                  expert_tokens_meta, apply_router_weight_on_input):
            if not self.frost.handles(hidden_states.shape[0]):
                return Cute.apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                                  activation, global_num_experts, expert_map, a1q_scale,
                                  a2_scale, workspace13, workspace2, expert_tokens_meta,
                                  apply_router_weight_on_input)
            pack = WeightPack()
            pack.prepare_for("frost_low_latency",
                             {"w1_weight": w1, "w2_weight": w2, "gated_weight_group_size": GROUP})
            output.copy_(self.frost._layer(Pack(hidden_states, None, topk_ids.int(),
                                                topk_weights.float()), pack))

    class Sampler:
        def __call__(self, logits, input_batch):
            return "sampled"

    @contextlib.contextmanager
    def autotune(on=True):
        state["tuning"] = on
        yield
        state["tuning"] = False

    class AutoTuner:
        profiling_cache = {("moe_cute", 1): ("runner", 3)}

        @classmethod
        def get(cls):
            return cls

    def fused_experts(x, w1, w2, topk_weights, topk_ids, activation=None):
        gate, up = w1[:, :I], w1[:, I:]
        return reference(x, topk_ids, topk_weights, up, gate, w2, dtype=torch.float32).to(BF16)

    modules = {
        "vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe":
            dict(FlashInferCuteDSLSm90Experts=Cute),
        "vllm.model_executor.layers.fused_moe.experts.flashinfer_frost_moe":
            dict(FlashInferFrostExperts=FrostExperts),
        "vllm.v1.worker.gpu.sample.sampler": dict(Sampler=Sampler),
        "vllm.model_executor.layers.fused_moe.activation":
            dict(MoEActivation=types.SimpleNamespace(SILU="silu")),
        "vllm.model_executor.layers.fused_moe.fused_moe": dict(fused_experts=fused_experts),
        "vllm.config": dict(set_current_vllm_config=lambda config: contextlib.nullcontext()),
        "flashinfer.fused_moe": dict(MoEActivationPack=Pack, MoEWeightPack=WeightPack,
                                     FrostLowLatencyConfig=FrostConfig),
        "flashinfer.autotuner": dict(autotune=autotune, AutoTuner=AutoTuner),
    }
    for name, attrs in modules.items():
        parts = name.split(".")
        for n in range(1, len(parts)):
            parent = ".".join(parts[:n])
            if parent not in sys.modules or isinstance(sys.modules[parent], types.ModuleType) \
                    and getattr(sys.modules[parent], "_numerics_fake", False):
                fake = types.ModuleType(parent)
                fake._numerics_fake = True
                monkeypatch.setitem(sys.modules, parent, fake)
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("frost_integration.numerics.extension", "frost_integration.numerics.layers"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    ext = importlib.import_module("frost_integration.numerics.extension")
    return types.SimpleNamespace(ext=ext, FrostExperts=FrostExperts, Sampler=Sampler, Cute=Cute)


def _model(fakes, layers=2):
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.layers = torch.nn.ModuleList()
    for n in range(layers):
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = torch.nn.Module()
        experts = torch.nn.Module()
        w13, w2 = _weights(10 + n)
        experts.w13_weight = torch.nn.Parameter(interleave(w13), requires_grad=False)
        experts.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        experts.quant_method = types.SimpleNamespace(
            moe_kernel=types.SimpleNamespace(fused_experts=fakes.FrostExperts()))
        layer.mlp.experts.routed_experts = experts
        root.model.layers.append(layer)
    return root


def _decode(fakes, model, prompt_len=3, steps=4, seed=5):
    """Prefill, then one-token steps through every layer, then the sampler, as the engine
    would call them."""
    g = torch.Generator().manual_seed(seed)
    sampler = fakes.Sampler()
    head = torch.randn(VOCAB, H, generator=g)
    blocks = [m for m in model.model.layers]
    for step in range(steps + 1):
        tokens = prompt_len if step == 0 else 1
        x = torch.randn(tokens, H, generator=g).to(BF16)
        for block in blocks:
            ex = block.mlp.experts.routed_experts
            fused = ex.quant_method.moe_kernel.fused_experts
            ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(tokens)]).int()
            w = torch.softmax(torch.randn(tokens, K, generator=g), -1)
            out = torch.empty_like(x)
            fakes.FrostExperts.apply(
                fused, out, x, w1=ex.w13_weight, w2=ex.w2_weight, topk_weights=w, topk_ids=ids,
                activation="silu", global_num_experts=E, expert_map=None, a1q_scale=None,
                a2_scale=None, workspace13=None, workspace2=None, expert_tokens_meta=None,
                apply_router_weight_on_input=False)
            x = (x.float() + out.float()).to(BF16)
        logits = x[-1:].float() @ head.T
        batch = types.SimpleNamespace(positions=torch.tensor([prompt_len - 1 + step]),
                                      logits_indices=torch.tensor([0]),
                                      input_ids=torch.tensor([7 + step]))
        assert sampler(logits, batch) == "sampled"


def _probe(fakes, model):
    probe = fakes.ext.NumericsProbe()
    probe.get_model = lambda: model
    probe.vllm_config = None
    return probe


def test_extension_counts_steps_switches_kernels_and_records(fakes, tmp_path):
    model = _model(fakes)
    probe = _probe(fakes, model)
    setup = probe.num_setup(watch=[5, 9])
    assert setup["experts"] == {"FrostExperts": 2} and setup["frost"] == {"2:True": 2}
    plan = dict(steps=[2], layers=[1])
    probe.num_plan(plan)
    probe.num_record(moe=True, full_at=[4])
    _decode(fakes, model)
    counts = probe.num_dump(str(tmp_path / "plan.pt"))
    data = torch.load(tmp_path / "plan.pt")
    assert counts == dict(logits=5, calls=2 * 5)
    assert data["paths"] == expected_paths(plan, 5, layers=2)
    assert data["paths"] != expected_paths({}, 5, layers=2)
    paths = {(c["step"], c["layer"]): c["path"] for c in data["calls"]}
    assert paths[(0, 0)] == paths[(0, 1)] == "cutedsl"
    assert [k for k, v in paths.items() if v == "frost"] == [(2, 1)]
    assert [r["pos"] for r in data["logits"]] == [2, 3, 4, 5, 6]
    assert [r["moe_step"] for r in data["logits"]] == [0, 1, 2, 3, 4]
    row = data["logits"][2]
    assert row["full"] is not None and data["logits"][1]["full"] is None
    assert row["top_ids"].shape == (64,) and row["watch"].shape == (2,)
    assert math.isclose(float(row["full"].exp().sum()), 1.0, rel_tol=1e-5)
    assert set(fakes.ext._S["templates"][0]) >= {"w1", "w2", "activation", "global_num_experts"}
    probe.num_tactics(str(tmp_path / "tactics.json"))


def test_compare_on_recorded_runs(fakes, tmp_path):
    model = _model(fakes)
    probe = _probe(fakes, model)
    probe.num_setup(watch=[5, 9])
    files = {}
    for name, plan in (("cute", dict(frost=False)), ("frost", {})):
        probe.num_plan(plan)
        probe.num_record(moe=True)
        _decode(fakes, model)
        files[name] = tmp_path / f"{name}.pt"
        probe.num_dump(str(files[name]))
        torch.save(dict(records=torch.load(files[name]), plan=plan, prompt_len=3), files[name])
    summary = probe.num_compare({k: str(v) for k, v in files.items()}, str(tmp_path / "c.pt"),
                                dict(steps=[1, 2, 3, 4], tactic_steps=[1], expert_steps=[4]))
    assert summary["errors"] == {}
    assert summary["rows"] == summary["patch_bitwise"] == summary["wrapper_bitwise"] == 16
    assert summary["recorded_bitwise"] == 16
    assert summary["stock_tactic"] == str(("warp_mma", 2, 2, 128))
    k = analysis.kernels(torch.load(tmp_path / "c.pt"))
    assert k["tactics_bitwise"] == dict(true=2 * 2 * 2, of=8, missing=0)
    assert k["stock_tuned_bitwise"]["true"] == 0 and k["experts"] == 2 * 2 * K
    assert not k["outliers"] and k["errors"]["frost"]["max"] < 0.05
    assert k["wrapper_tactic"] == [str(("ffma", 2, 1))]


# Reduction --------------------------------------------------------------------------


def _row(pos, top, watch=None, step=None):
    ids, lps = zip(*top, strict=True)
    return dict(pos=pos, input=0, moe_step=step, top_ids=torch.tensor(ids, dtype=torch.int32),
                top_lp=torch.tensor(lps), watch=None if watch is None else torch.tensor(watch),
                full=None)


def test_margin_change_and_swing():
    a = _row(0, [(1, -0.1), (2, -2.0), (3, -4.0)])
    b = _row(0, [(1, -0.2), (2, -1.5), (3, -4.0)])
    change, exact = analysis.margin_change(a, b)
    assert exact and math.isclose(change, 0.6, abs_tol=1e-6)
    sharp = _row(0, [(1, -0.1), (2, -0.6)])
    missing = _row(0, [(1, -0.1), (3, -3.0)])
    change, exact = analysis.margin_change(sharp, missing)
    assert not exact and math.isclose(change, 2.4, abs_tol=1e-6)
    s = _row(0, [(10, -0.5), (11, -1.0)])
    f = _row(0, [(11, -0.1), (10, -2.5)])
    swing = analysis.split_swing(s, f, 10, 11)
    assert swing["exact"] and math.isclose(swing["swing"], 2.9, abs_tol=1e-6)


def test_reduce_on_synthetic_outputs(tmp_path, monkeypatch):
    split, stock_tok, frost_tok, plen = 2, 10, 11, 3
    monkeypatch.setattr(analysis, "SPLIT", split)
    monkeypatch.setattr(analysis, "STOCK_TOKEN", stock_tok)
    monkeypatch.setattr(analysis, "FROST_TOKEN", frost_tok)
    common = [(5, -0.1), (6, -2.5), (stock_tok, -4.0), (frost_tok, -4.5)]

    def run(pick, plan, tokens=(5, 5, None, 5)):
        rows = [_row(plen - 1 + k, common, [-4.0, -4.5]) for k in range(4)]
        if pick == stock_tok:
            rows[split] = _row(plen - 1 + split, [(stock_tok, -0.5), (frost_tok, -1.0)],
                               [-0.5, -1.0])
        else:
            rows[split] = _row(plen - 1 + split, [(frost_tok, -0.125), (stock_tok, -2.5)],
                               [-2.5, -0.125])
        toks = [pick if t is None else t for t in tokens]
        calls = [dict(step=s, layer=0, path="x", x=torch.ones(1, H, dtype=BF16) * (1 + s),
                      ids=torch.zeros(1, K, dtype=torch.int32), w=torch.ones(1, K) / K,
                      out=torch.ones(1, H, dtype=BF16) * (s if pick == frost_tok else 0))
                 for s in range(4)]
        return dict(records=dict(logits=rows, calls=calls), prompt_len=plen, plan=plan,
                    tokens=toks, logprobs=[float(r["top_lp"][0]) for r in rows])

    rep = tmp_path / "replay"
    rep.mkdir()
    for name, pick in (("cute", stock_tok), ("frost", frost_tok), ("frost_at_split", frost_tok),
                       ("frost_before_split", stock_tok)):
        torch.save(run(pick, VARIANTS[name]), rep / f"{name}.pt")
    from cross_hardware_validation.benchmarks.serving.common import write

    write(rep / "sweeps.json", {"history_0_cute": dict(watch=[-0.5, -1.0], argmax=stock_tok),
                                "frost_again": dict(watch=[-2.5, -0.125], argmax=frost_tok)})
    nat = tmp_path / "natural"
    nat.mkdir()
    for arm, pick in (("stock", stock_tok), ("frost", frost_tok), ("triton", stock_tok)):
        torch.save({"agree-0": run(pick, {}), "agree-1": run(stock_tok, {}, (5, 5, 5, 5))},
                   nat / f"{arm}.pt")
    e2e1 = tmp_path / "e2e1"
    for arm, pick in (("stock", stock_tok), ("frost", frost_tok)):
        r = run(pick, {})
        write(e2e1 / f"{arm}_agree.json.gz", dict(requests=[
            dict(id="agree-0", tokens=r["tokens"], logprobs=r["logprobs"]),
            dict(id="agree-1", tokens=[5, 5, 5, 5], logprobs=r["logprobs"])]))
    s = analysis.reduce(tmp_path, e2e1=e2e1)
    r = s["replay"]
    assert r["flip"] and r["variants"]["frost"]["gap"] > 0 > r["variants"]["cute"]["gap"]
    assert r["sweep_consistency"] == {"history_0_cute": True, "frost_again": True}
    assert r["activations"]["prefill_identical"] and r["activations"]["first_differing"] == (1, 0)
    pairs = s["natural"]["pairs"]
    assert pairs["stock_frost"]["divergences"] == 1 and pairs["stock_triton"]["divergences"] == 0
    assert math.isclose(pairs["stock_frost"]["agree0"]["swing"], 2.875, abs_tol=1e-6)
    assert s["natural"]["arms"]["stock"]["same_as_e2e1"] == 2
    assert s["mode"]["stock"]["identical"] and s["verdict"]["flip_under_forcing"]
    assert (tmp_path / "summary.md").read_text().startswith("# Qwen3 numerics")
