"""CPU reduction of the Qwen3 numerics study into summary.json and summary.md.

Bands are set before the run:
- a Frost output is an outlier when its error against float64 is more than OUTLIER
  times the larger of CuTe-DSL's and Triton's errors on the same input, and above
  FLOOR;
- a logit perturbation is the change in log-odds between the first arm's top two tokens
  at a position both arms reached with the same tokens; TAILS are the distances counted;
- Frost's perturbations are comparable to Triton's when its tail rate is at most
  COMPARABLE times Triton's against the same stock arm.
"""

import argparse
import math
from pathlib import Path
from statistics import median

import torch

from cross_hardware_validation.benchmarks.serving.common import read, write

from .config import E2E1, FROST_TOKEN, PROMPT_ID, SPLIT, STOCK_TOKEN

OUTLIER = 3.0
FLOOR = 0.01
TAILS = (0.5, 1.0, 3.0)
COMPARABLE = 2.0
PAIRS = (("stock", "frost"), ("stock", "triton"), ("frost", "triton"))


def load(path):
    path = Path(path)
    return torch.load(path) if path.exists() else None


def distribution(values):
    if not values:
        return None
    v = sorted(values)

    def q(p):
        return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]

    return dict(n=len(v), median=q(0.5), p90=q(0.9), p99=q(0.99), max=v[-1],
                **{f"at_least_{t}": sum(x >= t for x in v) for t in TAILS})


def lookup(row, token):
    """A token's log-probability from a recorded top-k row, or the row's smallest value
    as an upper bound when the token is not listed."""
    ids = row["top_ids"].tolist()
    if token in ids:
        return float(row["top_lp"][ids.index(token)]), True
    return float(row["top_lp"][-1]), False


def rows_by_pos(records):
    return {r["pos"]: r for r in records["logits"]}


def margin_change(a, b):
    """Change in log-odds of a's top two tokens between rows a and b, a lower bound when
    one of them is missing from b's top-k."""
    t1, t2 = a["top_ids"][:2].tolist()
    ma = float(a["top_lp"][0]) - float(a["top_lp"][1])
    b1, f1 = lookup(b, t1)
    b2, f2 = lookup(b, t2)
    if f1 and f2:
        return abs(ma - (b1 - b2)), True
    if f1:
        # b's log-probability of t2 is at most b2, so its margin is at least b1 - b2.
        return max(0.0, (b1 - b2) - ma), False
    if f2:
        # b's log-probability of t1 is at most b1, so its margin is at most b1 - b2.
        return max(0.0, ma - (b1 - b2)), False
    return 0.0, False


def split_swing(a, b, token_a, token_b):
    """Log-odds swing between the two candidates at a divergence: how far a prefers its
    token plus how far b prefers its own. A lower bound when one is unlisted."""
    lp_aa, _ = lookup(a, token_a)
    lp_ab, fa = lookup(a, token_b)
    lp_bb, _ = lookup(b, token_b)
    lp_ba, fb = lookup(b, token_a)
    return dict(gap_a=lp_aa - lp_ab, gap_b=lp_bb - lp_ba, swing=(lp_aa - lp_ab) + (lp_bb - lp_ba),
                exact=fa and fb, p_a=math.exp(lp_aa), p_b=math.exp(lp_bb))


# Teacher-forced replay -------------------------------------------------------------


def at_split(records, prompt_len):
    row = rows_by_pos(records)[prompt_len - 1 + SPLIT]
    stock_lp, frost_lp = row["watch"].tolist()
    return dict(argmax=int(row["top_ids"][0]), stock_lp=stock_lp, frost_lp=frost_lp,
                gap=frost_lp - stock_lp, p_stock=math.exp(stock_lp), p_frost=math.exp(frost_lp))


def per_step(a, b):
    """Logit perturbations between two forced runs of the same tokens, step by step."""
    ra, rb = rows_by_pos(a), rows_by_pos(b)
    out = []
    for pos in sorted(set(ra) & set(rb)):
        change, exact = margin_change(ra[pos], rb[pos])
        out.append(dict(pos=pos, change=change, exact=exact,
                        same_top=int(ra[pos]["top_ids"][0]) == int(rb[pos]["top_ids"][0])))
    return out


def activations(a, b):
    """Relative L2 distance between two forced runs' MoE inputs and outputs per layer
    and step; step 0 is the prefill, where both run CuTe-DSL."""
    key = lambda c: (c["step"], c["layer"])  # noqa: E731
    ca, cb = {key(c): c for c in a["calls"]}, {key(c): c for c in b["calls"]}
    rows, prefill_same = [], True
    for k in sorted(set(ca) & set(cb)):
        x, y = ca[k], cb[k]
        if k[0] == 0:
            prefill_same &= torch.equal(x["x"], y["x"]) and torch.equal(x["out"], y["out"])
            continue
        rows.append(dict(step=k[0], layer=k[1],
                         x=_rel(y["x"], x["x"]), out=_rel(y["out"], x["out"]),
                         same_route=torch.equal(x["ids"], y["ids"])))
    steps = sorted({r["step"] for r in rows})
    by_step = [dict(step=s, x_median=median(r["x"] for r in rows if r["step"] == s),
                    x_max=max(r["x"] for r in rows if r["step"] == s),
                    out_median=median(r["out"] for r in rows if r["step"] == s),
                    routes_changed=sum(not r["same_route"] for r in rows if r["step"] == s))
               for s in steps]
    split = [r for r in rows if r["step"] == SPLIT]
    first = [r for r in rows if r["step"] == 1]
    return dict(prefill_identical=prefill_same, by_step=by_step,
                split_by_layer=split, first_step_by_layer=first,
                first_differing=min(((r["step"], r["layer"]) for r in rows if r["out"] > 0),
                                    default=None),
                calls=len(rows))


def _rel(got, ref):
    ref = ref.double()
    return float((got.double() - ref).norm() / ref.norm().clamp_min(1e-300))


def kernels(compare):
    if compare is None:
        return None
    rows = compare["rows"]
    names = ("cute", "frost", "direct", "stock", "stock_tuned", "triton")
    errors = {n: distribution([r[n] for r in rows if r[n] is not None]) for n in names}
    outliers = [r for r in rows if r["frost"] is not None
                and r["frost"] > FLOOR
                and r["frost"] > OUTLIER * max(r["cute"] or 0, r["triton"] or 0)]
    worst = sorted(rows, key=lambda r: -(r["frost"] or 0))[:10]
    ratios = [r["frost"] / r["cute"] for r in rows if r["frost"] and r["cute"]]
    experts = compare["experts"]
    expert_outliers = [e for e in experts if e["frost"] is not None and e["frost"] > FLOOR
                       and e["frost"] > OUTLIER * max(e["cute"] or 0, e["triton"] or 0)]

    def count(field, source=rows):
        vals = [r[field] for r in source if r[field] is not None]
        return dict(true=sum(vals), of=len(vals), missing=len(source) - len(vals))

    return dict(
        rows=len(rows), errors=errors, frost_over_cute=distribution(ratios),
        frost_vs_cute=distribution([r["frost_vs_cute"] for r in rows if r["frost_vs_cute"]]),
        triton_vs_cute=distribution([r["triton_vs_cute"] for r in rows if r["triton_vs_cute"]]),
        patch_bitwise=count("patch_bitwise"), wrapper_bitwise=count("wrapper_bitwise"),
        recorded_bitwise=count("recorded_bitwise"),
        stock_tuned_bitwise=count("stock_tuned_bitwise"),
        tactics_bitwise=count("bitwise", compare["tactics"]),
        tactics=sorted({t["tactic"] for t in compare["tactics"]}),
        wrapper_tactic=sorted({r["tactic"] for r in rows}), stock_tactic=compare["stock_tactic"],
        outliers=outliers, worst=worst, experts=len(experts),
        expert_errors={n: distribution([e[n] for e in experts if e[n] is not None])
                       for n in ("cute", "frost", "triton")},
        expert_outliers=expert_outliers, errors_seen=compare.get("errors", {}),
    )


def replay(root):
    d = root / "replay"
    runs = {name: load(d / f"{name}.pt") for name in
            ("cute", "frost", "frost_at_split", "frost_before_split")}
    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        return None
    variants = {k: dict(at_split(v["records"], v["prompt_len"]), plan=v["plan"])
                for k, v in runs.items()}
    out = dict(variants=variants)
    if "cute" in runs and "frost" in runs:
        cute, frost = runs["cute"], runs["frost"]
        steps = per_step(cute["records"], frost["records"])
        out.update(
            flip=variants["cute"]["argmax"] == STOCK_TOKEN
            and variants["frost"]["argmax"] == FROST_TOKEN,
            per_step=steps,
            perturbation=distribution([s["change"] for s in steps]),
        )
        # Archived copies may drop the per-layer activations to save space.
        if cute["records"].get("calls") and frost["records"].get("calls"):
            out["activations"] = activations(cute["records"], frost["records"])
    sweeps = read(d / "sweeps.json") if (d / "sweeps.json").exists() else {}
    table = {}
    for name, r in sweeps.items():
        stock_lp, frost_lp = r["watch"]
        table[name] = dict(argmax=r["argmax"], gap=frost_lp - stock_lp)
    out["sweeps"] = table
    consistency = {}
    for sweep, variant in (("history_0_cute", "cute"), ("history_52_frost", "frost"),
                           ("history_0_frost", "frost_at_split"),
                           ("history_52_cute", "frost_before_split"), ("frost_again", "frost")):
        if sweep in table and variant in variants:
            consistency[sweep] = table[sweep]["gap"] == variants[variant]["gap"]
    out["sweep_consistency"] = consistency
    out["kernels"] = kernels(load(d / "compare.pt"))
    return out


# Production graph-mode runs ---------------------------------------------------------


def natural(root, e2e1):
    d = root / "natural"
    arms = {a: load(d / f"{a}.pt") for a in ("stock", "frost", "triton")}
    arms = {k: v for k, v in arms.items() if v is not None}
    if not arms:
        return None
    out = dict(arms={}, pairs={})
    for arm, runs in arms.items():
        hook = []
        for r in runs.values():
            rows = rows_by_pos(r["records"])
            for k, (t, lp) in enumerate(zip(r["tokens"], r["logprobs"], strict=True)):
                row = rows.get(r["prompt_len"] - 1 + k)
                if row is not None:
                    hook.append(abs(lookup(row, t)[0] - lp))
        info = dict(prompts=len(runs), hook_vs_api=max(hook) if hook else None)
        ref = e2e1.get(arm)
        if ref:
            same = [pid for pid, r in runs.items()
                    if pid in ref and r["tokens"] == ref[pid]["tokens"]]
            diffs = [abs(x - y) for pid in same
                     for x, y in zip(runs[pid]["logprobs"], ref[pid]["logprobs"], strict=True)]
            info.update(same_as_e2e1=len(same), e2e1_logprob_max_diff=max(diffs) if diffs else None)
        out["arms"][arm] = info
    for a, b in PAIRS:
        if a not in arms or b not in arms:
            continue
        splits, changes = [], []
        for pid, ra in arms[a].items():
            rb = arms[b][pid]
            pa, pb = rows_by_pos(ra["records"]), rows_by_pos(rb["records"])
            first = next((k for k, (x, y) in enumerate(zip(ra["tokens"], rb["tokens"])) if x != y),
                         None)
            last = len(ra["tokens"]) if first is None else first + 1
            for k in range(last):
                pos = ra["prompt_len"] - 1 + k
                if pos in pa and pos in pb:
                    change, exact = margin_change(pa[pos], pb[pos])
                    changes.append(change)
            if first is not None:
                pos = ra["prompt_len"] - 1 + first
                splits.append(dict(prompt=pid, step=first, token_a=ra["tokens"][first],
                                   token_b=rb["tokens"][first],
                                   **split_swing(pa[pos], pb[pos], ra["tokens"][first],
                                                 rb["tokens"][first])))
        out["pairs"][f"{a}_{b}"] = dict(
            divergences=len(splits), identical=len(arms[a]) - len(splits),
            swing=distribution([s["swing"] for s in splits]), splits=splits,
            perturbation=distribution(changes),
            agree0=next((s for s in splits if s["prompt"] == PROMPT_ID), None),
        )
    return out


def mode(root):
    """agree-0 in production graph mode against the forced replay without graphs, at the
    steps where both decode the same tokens (up to the split)."""
    nat, rep = root / "natural", root / "replay"
    out = {}
    for arm, variant in (("stock", "cute"), ("frost", "frost")):
        n, r = load(nat / f"{arm}.pt"), load(rep / f"{variant}.pt")
        if n is None or r is None:
            continue
        a, b = n[PROMPT_ID], r
        rows_a, rows_b = rows_by_pos(a["records"]), rows_by_pos(b["records"])
        limit = a["prompt_len"] - 1 + SPLIT
        diffs, identical = [], True
        for pos in sorted(p for p in set(rows_a) & set(rows_b) if p <= limit):
            x, y = rows_a[pos], rows_b[pos]
            identical &= (torch.equal(x["top_ids"], y["top_ids"])
                          and torch.equal(x["top_lp"], y["top_lp"]))
            diffs.append(float((x["top_lp"] - y["top_lp"]).abs().max())
                         if torch.equal(x["top_ids"], y["top_ids"]) else float("inf"))
        out[arm] = dict(steps=len(diffs), identical=identical,
                        max_diff=max(diffs) if diffs else None,
                        split=at_split(a["records"], a["prompt_len"]))
    return out


def verdict(rep, nat):
    k = (rep or {}).get("kernels") or {}
    checks = {}
    if k:
        checks["patch_bitwise"] = (k["patch_bitwise"]["of"] > 0
                                   and k["patch_bitwise"]["true"] == k["patch_bitwise"]["of"]
                                   and k["tactics_bitwise"]["true"] == k["tactics_bitwise"]["of"])
        checks["wrapper_bitwise"] = (k["wrapper_bitwise"]["of"] > 0
                                     and k["wrapper_bitwise"]["true"] == k["wrapper_bitwise"]["of"])
        checks["rerun_reproduces_production"] = (
            k["recorded_bitwise"]["true"] == k["recorded_bitwise"]["of"] > 0)
        checks["no_frost_outliers"] = not k["outliers"] and not k["expert_outliers"]
    if rep and "flip" in rep:
        checks["flip_under_forcing"] = rep["flip"]
    pairs = (nat or {}).get("pairs", {})
    f, t = pairs.get("stock_frost"), pairs.get("stock_triton")
    if f and t and f["perturbation"] and t["perturbation"]:
        rates = {}
        for tail in TAILS:
            rf = f["perturbation"][f"at_least_{tail}"] / f["perturbation"]["n"]
            rt = t["perturbation"][f"at_least_{tail}"] / t["perturbation"]["n"]
            rates[str(tail)] = dict(frost=rf, triton=rt)
        checks["tail_rates"] = rates
        checks["frost_comparable_to_triton"] = all(
            r["frost"] <= COMPARABLE * r["triton"] or r["frost"] == 0 for r in rates.values())
        checks["triton_has_3_nat_swing"] = bool(t["swing"]) and t["swing"]["max"] >= 3
    return checks


def markdown(s):
    lines = ["# Qwen3 numerics: e2e1 agree-0 divergence at token 53", ""]
    rep, nat, k = s.get("replay") or {}, s.get("natural") or {}, None
    if rep:
        lines += ["## Teacher-forced replay (no CUDA graphs, e2e1 stock tokens)", "",
                  "| variant | argmax | p(7046) | p(678) | log-odds 678 over 7046 |",
                  "|---|---|---|---|---|"]
        for name, v in rep["variants"].items():
            lines.append(f"| {name} | {v['argmax']} | {v['p_stock']:.3f} | {v['p_frost']:.3f} "
                         f"| {v['gap']:+.3f} |")
        if "activations" in rep:
            a = rep["activations"]
            lines += ["", f"Prefill MoE identical in both runs: {a['prefill_identical']}. "
                      f"First differing MoE output (step, layer): {a['first_differing']}."]
        k = rep.get("kernels")
    if k:
        e = k["errors"]
        lines += ["", "## Kernels against float64, recorded inputs", "",
                  "| kernel | median | p99 | max |", "|---|---|---|---|"]
        for n, d in e.items():
            if d:
                lines.append(f"| {n} | {d['median']:.2e} | {d['p99']:.2e} | {d['max']:.2e} |")
        lines += ["", f"Patch bitwise: {k['patch_bitwise']}; tactics: {k['tactics_bitwise']}; "
                  f"wrapper: {k['wrapper_bitwise']}; re-run reproduces the replay: "
                  f"{k['recorded_bitwise']}. Wrapper tactic {k['wrapper_tactic']}, stock Frost "
                  f"tuned {k['stock_tactic']}. Frost outliers: {len(k['outliers'])}, expert "
                  f"outliers: {len(k['expert_outliers'])}. Errors: {k['errors_seen'] or 'none'}."]
    if nat:
        lines += ["", "## Production graph mode, 32 prompts x 128 tokens", "",
                  "| pair | divergences | max swing | perturbations >=1 / >=3 nats (of n) |",
                  "|---|---|---|---|"]
        for name, p in nat["pairs"].items():
            sw, pt = p["swing"], p["perturbation"]
            lines.append(f"| {name} | {p['divergences']} | {sw['max'] if sw else 0:.2f} | "
                         f"{pt['at_least_1.0'] if pt else 0} / {pt['at_least_3.0'] if pt else 0} "
                         f"({pt['n'] if pt else 0}) |")
        lines += ["", "Arms: " + "; ".join(f"{a}: {v}" for a, v in nat["arms"].items())]
    if s.get("mode"):
        lines += ["", "Graph mode against the replay: " + "; ".join(
            f"{a}: identical={m['identical']}, max diff {m['max_diff']}"
            for a, m in s["mode"].items())]
    lines += ["", "Checks: " + ", ".join(f"{k}={v}" for k, v in s["verdict"].items()
                                          if k != "tail_rates")]
    return "\n".join(lines) + "\n"


def e2e1_outputs(path):
    out = {}
    for arm in ("stock", "frost"):
        f = Path(path) / f"{arm}_agree.json.gz"
        if f.exists():
            out[arm] = {r["id"]: r for r in read(f)["requests"]}
    return out


def reduce(root, e2e1=E2E1):
    root = Path(root)
    rep = replay(root)
    nat = natural(root, e2e1_outputs(e2e1))
    summary = dict(session=read(root / "session.json") if (root / "session.json").exists() else {},
                   replay=rep, natural=nat, mode=mode(root), verdict=verdict(rep, nat))
    torch.save(summary, root / "summary.pt")
    write(root / "summary.json", _jsonable(summary))
    (root / "summary.md").write_text(markdown(summary), encoding="utf-8")
    return summary


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.tolist()
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--e2e1", default=E2E1)
    s = reduce(p.parse_args().root, p.parse_args().e2e1)
    print(s["verdict"])
