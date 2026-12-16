"""CPU reduction of one model's end-to-end study: paired ratios, graphs, memory, accuracy.

Ratios follow Srikar's `reduce.comparisons`: one repetition is one sampling unit, latency
is stock over frost and throughput frost over stock (above 1 favors frost), with the
median, range and a 95% percentile bootstrap of 1,500 whole-repetition resamples.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

from cross_hardware_validation.benchmarks.serving.common import quantile, read, write

from .workload import EXPERTS, FATAL_JIT, MODELS, TIMED

LATENCY = ("itl_p50_ms", "tpot_p50_ms", "ttft_p50_ms", "e2e_p50_ms")
METRICS = {"decode": (*LATENCY, "tok_s"), "long": (*LATENCY, "tok_s"),
           "prefill2k": ("ttft_p50_ms", "ttft_mean_ms", "req_s"),
           "prefill1k": ("ttft_p50_ms", "ttft_mean_ms", "req_s")}
THROUGHPUT = ("tok_s", "req_s")
# Pre-set bands: no median ratio below PARITY anywhere, and the KV cache within 1%.
PARITY = 0.98
KV_BAND = 0.99
ARMS = ("stock", "frost")
GPU_COLUMNS = ("samples", "sm_mhz_median", "sm_mhz_min", "temp_c_max", "power_w_mean")


def save(file, rows):
    rows = list(rows)
    if rows:
        with file.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def ratio_stats(values):
    rng = random.Random(10037)
    boot = ([median(rng.choices(values, k=len(values))) for _ in range(1500)]
            if len(values) >= 3 else [])
    return dict(ratio=median(values), min=min(values), max=max(values),
                lo=quantile(boot, 0.025), hi=quantile(boot, 0.975), pairs=len(values))


def load_trials(root):
    trials = defaultdict(dict)
    for path in sorted((root / "raw").glob("*.json.gz")):
        r = read(path)
        trials[r["family"], r["concurrency"], r["repetition"]][r["variant"]] = r
    return trials


def trial_rows(trials):
    for (family, c, rep), arms in sorted(trials.items()):
        for arm, r in sorted(arms.items()):
            gpu = r.get("gpu") or {}
            yield dict(variant=arm, family=family, concurrency=c, repetition=rep,
                       deployment=r["deployment"],
                       memory_mib=(r.get("memory") or {}).get("used_mib"), **r["metrics"],
                       **{f"gpu_{k}": gpu.get(k) for k in GPU_COLUMNS})


def spread(trials, k):
    """Largest ratio between two deployments' mean values within one arm, minus 1. Paired
    repetitions share deployments, so this is the deployment-level noise a ratio sits on."""
    worst = 0.0
    for arm in ARMS:
        by = defaultdict(list)
        for t in trials:
            by[t[arm]["deployment"]].append(t[arm]["metrics"][k])
        means = [sum(v) / len(v) for v in by.values()]
        worst = max(worst, max(means) / min(means) - 1)
    return worst


def cells(trials):
    rows = []
    for family, c in TIMED:
        group = [v for (f, cc, _), v in sorted(trials.items())
                 if (f, cc) == (family, c) and set(ARMS) <= set(v)]
        pairs = [(v["stock"], v["frost"]) for v in group]
        if not pairs:
            continue
        for k in METRICS[family]:
            values = [f["metrics"][k] / s["metrics"][k] if k in THROUGHPUT
                      else s["metrics"][k] / f["metrics"][k] for s, f in pairs]
            rows.append(dict(family=family, concurrency=c, metric=k,
                             stock=median(s["metrics"][k] for s, _ in pairs),
                             frost=median(f["metrics"][k] for _, f in pairs),
                             **ratio_stats(values), spread=spread(group, k)))
    return rows


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def agreement(root):
    """Both arms' greedy outputs for the same prompts, one request at a time."""
    files = [root / "accuracy" / f"{arm}_agree.json.gz" for arm in ARMS]
    if not all(f.exists() for f in files):
        return None
    s, f = (read(p)["requests"] for p in files)
    firsts, deltas, at_split = [], [], []
    for a, b in zip(s, f, strict=True):
        i = first_difference(a["tokens"], b["tokens"])
        n = len(a["tokens"]) if i is None else i
        firsts.append(i)
        deltas += [abs(x - y) for x, y in zip(a["logprobs"][:n], b["logprobs"][:n])]
        if i is not None:
            at_split.append(dict(position=i, stock=math.exp(a["logprobs"][i]),
                                 frost=math.exp(b["logprobs"][i])))
    split = [i for i in firsts if i is not None]
    return dict(
        prompts=len(s),
        tokens_each=len(s[0]["tokens"]),
        exact=firsts.count(None),
        matched_token_share=sum(len(a["tokens"]) if i is None else i
                                for a, i in zip(s, firsts)) / sum(len(a["tokens"]) for a in s),
        first_difference_min=min(split, default=None),
        first_difference_median=median(split) if split else None,
        prefix_logprob_delta_max=max(deltas, default=0.0),
        prefix_logprob_delta_median=median(deltas) if deltas else 0.0,
        chosen_probability_at_split=at_split,
    )


def timed_agreement(trials):
    """Both arms' greedy tokens for the same timed request in each decode cell."""
    out = {}
    for (family, c, _), v in sorted(trials.items()):
        if family != "decode" or not set(ARMS) <= set(v):
            continue
        row = out.setdefault(str(c), dict(requests=0, exact=0, firsts=[]))
        for a, b in zip(v["stock"]["requests"], v["frost"]["requests"], strict=True):
            i = first_difference(a["tokens"], b["tokens"])
            row["requests"] += 1
            row["exact"] += i is None
            row["firsts"] += [] if i is None else [i]
    for row in out.values():
        firsts = row.pop("firsts")
        row["first_difference_median"] = median(firsts) if firsts else None
    return out


def determinism(root, trials):
    """Repeated greedy prompts within each arm: rechecks in later deployments against the
    first, and every pair of runs of a prompt in the one-request decode cell, split by
    whether both runs were in the same deployment. Each deployment tunes its own tactics,
    so only same-deployment pairs can be expected to match bitwise."""
    out = {}
    for arm in ARMS:
        row = dict(recheck_requests=0, recheck_identical=0, same_pairs=0, same_identical=0,
                   cross_pairs=0, cross_identical=0)
        gold = root / "accuracy" / f"{arm}_agree.json.gz"
        if gold.exists():
            first = {r["id"]: r["tokens"] for r in read(gold)["requests"]}
            for path in sorted((root / "accuracy").glob(f"{arm}_recheck_*.json.gz")):
                for r in read(path)["requests"]:
                    row["recheck_requests"] += 1
                    row["recheck_identical"] += r["tokens"] == first[r["id"]]
        runs = defaultdict(list)
        for (family, c, _), v in sorted(trials.items()):
            if (family, c) != ("decode", 1) or arm not in v:
                continue
            for req, prompt in zip(v[arm]["requests"], v[arm]["prompts"], strict=True):
                runs[prompt].append((v[arm]["deployment"], req["tokens"]))
        for seen in runs.values():
            for i, (dep, tokens) in enumerate(seen):
                for other, other_tokens in seen[i + 1:]:
                    kind = "same" if dep == other else "cross"
                    row[f"{kind}_pairs"] += 1
                    row[f"{kind}_identical"] += tokens == other_tokens
        out[arm] = row
    return out


NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def number(text):
    found = NUMBER.findall(text or "")
    return float(found[-1].replace(",", "")) if found else None


def predicted(text):
    boxed = BOXED.findall(text or "")
    return number(boxed[-1]) if boxed else number(text)


def mcnemar(b, c):
    """Exact two-sided McNemar p-value from the discordant counts."""
    n = b + c
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def gsm8k(root):
    files = [root / "accuracy" / f"{arm}_gsm8k.json.gz" for arm in ARMS]
    if not all(f.exists() for f in files):
        return None
    runs = [read(p) for p in files]
    right = [[(p := predicted(r["text"])) is not None and abs(p - number(r["gold"])) < 1e-6
              for r in run["requests"]] for run in runs]
    s, f = right
    stock_only = sum(a and not b for a, b in zip(s, f))
    frost_only = sum(b and not a for a, b in zip(s, f))
    return dict(
        problems=len(s),
        stock_accuracy=sum(s) / len(s),
        frost_accuracy=sum(f) / len(f),
        both=sum(a and b for a, b in zip(s, f)),
        stock_only=stock_only,
        frost_only=frost_only,
        p_value=mcnemar(stock_only, frost_only),
        identical_outputs=sum(a["tokens"] == b["tokens"]
                              for a, b in zip(runs[0]["requests"], runs[1]["requests"])),
        concurrency=runs[0]["concurrency"],
        tok_s={arm: run["metrics"]["tok_s"] for arm, run in zip(ARMS, runs)},
    )


def deployments(root):
    recs = [read(p) | {"name": p.stem} for p in sorted((root / "deployments").glob("*.json"))]
    return sorted(recs, key=lambda r: int(r["name"].split("_")[0]))


def graphs(recs, model):
    """Kernel each captured graph size baked in, per MoE layer, and what ran outside."""
    layers, cutoff = model["layers"], model["cutoff"]
    out = {}
    for rec in recs:
        status = rec["startup_status"]
        captured = defaultdict(dict)
        for r in status["captured"]:
            captured[r["tokens"]][r["path"]] = r["calls"] / layers
        eager = defaultdict(lambda: dict(calls=0, tokens_min=None, tokens_max=None, at_cutoff=0))
        for r in (rec.get("status") or {}).get("eager", []):
            e = eager[r["path"]]
            e["calls"] += r["calls"]
            e["tokens_min"] = min(r["tokens"], e["tokens_min"] or r["tokens"])
            e["tokens_max"] = max(r["tokens"], e["tokens_max"] or r["tokens"])
            e["at_cutoff"] += r["calls"] if r["tokens"] <= cutoff else 0
        arm = rec["arm"]
        frost = {t for t, v in captured.items() if v.get("frost")}
        ok = status["experts"] == {EXPERTS[arm]: layers} and all(
            float(n).is_integer() for v in captured.values() for n in v.values())
        if arm == "frost":
            sizes = {t for t in captured if t <= cutoff}
            ok = ok and frost == sizes and 1 in sizes and not any(
                captured[t].get("cutedsl") for t in sizes)
        else:
            ok = ok and not frost
        out.setdefault(arm, []).append(dict(
            deployment=rec["name"], ok=ok, graph_mode=rec["graph_mode"],
            capture_sizes=rec["capture_sizes"], experts=status["experts"],
            frost_max_tokens=status["frost_max_tokens"],
            captured={str(t): v for t, v in sorted(captured.items())}, eager=dict(eager)))
    return out


def memory(recs):
    out = {}
    for arm in ARMS:
        rows = [r for r in recs if r["arm"] == arm]
        if not rows:
            continue
        def mid(get):
            values = [v for v in map(get, rows) if v is not None]
            return median(values) if values else None

        out[arm] = dict(
            deployments=len(rows),
            kv_cache_tokens=sorted({r["kv_cache_tokens"] for r in rows}),
            num_gpu_blocks=sorted({r["num_gpu_blocks"] for r in rows}),
            used_mib_startup=mid(lambda r: (r["memory"] or {}).get("used_mib")),
            used_mib_end=mid(lambda r: (r.get("memory_end") or {}).get("used_mib")),
            torch_max_reserved_gib=mid(
                lambda r: r["startup_status"]["torch_memory"]["max_reserved"] / 2**30),
            startup_s=mid(lambda r: r["startup_s"]),
        )
    return out


def kernels(root):
    """Kernels seen only in one arm while graph-replayed decode ran at each concurrency."""
    files = {arm: root / "trace" / f"{arm}.json" for arm in ARMS}
    if not all(f.exists() for f in files.values()):
        return None
    traces = {arm: read(f) for arm, f in files.items()}
    out = {}
    for c in traces["stock"]:
        names = {}
        for arm in ARMS:
            rows = traces[arm][c]["kernels"]
            names[arm] = {} if isinstance(rows, dict) else {r["name"]: r["count"] for r in rows}
        out[c] = {f"{arm}_only": {k: v for k, v in names[arm].items() if k not in names[other]}
                  for arm, other in (("stock", "frost"), ("frost", "stock"))}
        out[c]["errors"] = [traces[a][c]["kernels"] for a in ARMS
                            if isinstance(traces[a][c]["kernels"], dict)]
    return out


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def tactic_view(recs, trials):
    """Per deployment, the Frost tactic at each batch size, a fingerprint of the CuTe-DSL
    tactics and the deployment's mean one- and two-request ITL, so slow deployments can be
    lined up with what the tuner chose. None for runs that did not record tactics."""
    itl = defaultdict(lambda: defaultdict(list))
    for (family, c, _), arms in trials.items():
        if family == "decode" and c in (1, 2):
            for t in arms.values():
                itl[t["deployment"]][c].append(t["metrics"]["itl_p50_ms"])
    rows = []
    for rec in recs:
        table = rec.get("tactics")
        if table is None:
            continue
        frost = {str(r["tokens"]): r["tactic"] for r in table if r["kind"] == "frost"}
        cute = {str(r["tokens"]): r["tactic"] for r in table if r["kind"] == "cutedsl"}
        fingerprint = hashlib.sha1(json.dumps(cute, sort_keys=True).encode()).hexdigest()[:8]
        mine = itl[rec["name"]]
        rows.append(dict(deployment=rec["name"], arm=rec["arm"], pinned=bool(rec.get("pinned")),
                         frost=frost, cutedsl_id=fingerprint, cutedsl=cute,
                         itl_c1_ms=_mean(mine[1]), itl_c2_ms=_mean(mine[2])))
    if not rows:
        return None
    frost_sets = {json.dumps(r["frost"], sort_keys=True) for r in rows if r["arm"] == "frost"}
    return dict(deployments=rows, frost_sets=len(frost_sets),
                cutedsl_sets=len({r["cutedsl_id"] for r in rows}))


def telemetry_view(trials):
    """GPU clocks, temperature and power per deployment, over its timed trials."""
    by = defaultdict(list)
    for arms in trials.values():
        for t in arms.values():
            if (t.get("gpu") or {}).get("samples"):
                by[t["deployment"]].append(t["gpu"])
    out = {}
    for dep, gpus in sorted(by.items()):

        def field(k, gpus=gpus):
            return [g[k] for g in gpus if g.get(k) is not None]

        sm = field("sm_mhz_median")
        out[dep] = dict(trials=len(gpus), samples=sum(g["samples"] for g in gpus),
                        sm_mhz_median=median(sm) if sm else None,
                        sm_mhz_min=min(field("sm_mhz_min"), default=None),
                        temp_c_max=max(field("temp_c_max"), default=None),
                        power_w_mean=_mean(field("power_w_mean")),
                        reasons=sorted(set().union(*(g.get("reasons", []) for g in gpus))))
    return out or None


def jit_trials(trials):
    """Timed trials during which a kernel compiled, with what compiled."""
    return [dict(variant=arm, family=f, concurrency=c, repetition=rep,
                 deployment=t["deployment"], jit=t["jit"])
            for (f, c, rep), arms in sorted(trials.items()) for arm, t in sorted(arms.items())
            if t.get("jit")]


def verdict(model, ratios, graph, mem, det, gsm, recs=()):
    cutoff = model["cutoff"]
    itl = [r for r in ratios if r["family"] == "decode" and r["concurrency"] <= cutoff
           and r["metric"] == "itl_p50_ms"]
    checks = dict(
        backend_and_graphs=bool(graph) and all(d["ok"] for v in graph.values() for d in v),
        decode_faster_at_cutoff=bool(itl) and all((r["lo"] or r["ratio"]) > 1 for r in itl),
        no_median_below_parity=bool(ratios) and all(r["ratio"] >= PARITY for r in ratios),
        reproducible_within_deployment=all(0 < v["same_pairs"] == v["same_identical"]
                                           for v in det.values()),
        kv_cache_kept=set(ARMS) <= set(mem) and max(mem["stock"]["kv_cache_tokens"]) > 0
        and min(mem["frost"]["kv_cache_tokens"]) >= KV_BAND * max(mem["stock"]["kv_cache_tokens"]),
    )
    if gsm:
        checks["gsm8k_within_noise"] = gsm["p_value"] >= 0.05
    if any("jit" in (r.get("status") or {}) for r in recs):
        checks["no_moe_jit_during_inference"] = all(
            "jit" in (r.get("status") or {})
            and not any(j["backend"] in FATAL_JIT for j in r["status"]["jit"]) for r in recs)
    pinned = [r for r in recs if r.get("pinned")]
    if pinned:
        checks["served_pinned_tactics"] = all(not r.get("pinned_problems") for r in pinned)
    return checks


def markdown(name, summary):
    lines = [f"# End-to-end: {name}", "", f"Status: {summary['session'].get('status')}", "",
             "| cell | metric | stock | frost | ratio | range | 95% CI | pairs "
             "| deployment spread |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summary["ratios"]:
        ci = f"{r['lo']:.3f}–{r['hi']:.3f}" if r["lo"] is not None else "—"
        lines.append(f"| {r['family']} c{r['concurrency']} | {r['metric']} | {r['stock']:.3f} | "
                     f"{r['frost']:.3f} | {r['ratio']:.3f} | {r['min']:.3f}–{r['max']:.3f} | "
                     f"{ci} | {r['pairs']} | {r['spread']:.1%} |")
    lines.append("")
    if a := summary["agreement"]:
        lines.append(f"Greedy agreement: {a['exact']} of {a['prompts']} prompts identical over "
                     f"{a['tokens_each']} tokens; median first difference at token "
                     f"{a['first_difference_median']}.")
    for arm, d in summary["determinism"].items():
        lines.append(f"Repeats, {arm}: {d['same_identical']}/{d['same_pairs']} identical in one "
                     f"deployment, {d['cross_identical']}/{d['cross_pairs']} across deployments, "
                     f"rechecks {d['recheck_identical']}/{d['recheck_requests']}.")
    for arm, m in summary["memory"].items():
        lines.append(f"Memory, {arm}: KV cache {m['kv_cache_tokens']} tokens, torch max "
                     f"reserved {m['torch_max_reserved_gib']:.2f} GiB, median startup "
                     f"{m['startup_s']:.0f} s.")
    if g := summary["gsm8k"]:
        lines.append(f"GSM8K ({g['problems']} problems, c={g['concurrency']}): stock "
                     f"{g['stock_accuracy']:.1%}, frost {g['frost_accuracy']:.1%}, discordant "
                     f"{g['stock_only']}/{g['frost_only']}, McNemar p={g['p_value']:.2f}.")
    if t := summary.get("tactics"):
        lines += ["", f"Tactics: {t['frost_sets']} distinct Frost sets across Frost deployments, "
                  f"{t['cutedsl_sets']} distinct CuTe-DSL sets.", "",
                  "| deployment | pinned | Frost tactic by batch | CuTe-DSL set | ITL c1 (ms) "
                  "| ITL c2 (ms) |", "|---|---|---|---|---|---|"]
        for r in t["deployments"]:
            itl = [f"{v:.3f}" if v is not None else "—" for v in (r["itl_c1_ms"], r["itl_c2_ms"])]
            frost = "; ".join(f"{k}: {v}" for k, v in sorted(r["frost"].items())) or "—"
            lines.append(f"| {r['deployment']} | {r['pinned']} | {frost} | {r['cutedsl_id']} | "
                         f"{itl[0]} | {itl[1]} |")
    for j in summary.get("jit_trials") or []:
        lines.append(f"Compiled during {j['variant']} {j['family']} c{j['concurrency']} "
                     f"rep {j['repetition']} ({j['deployment']}): {j['jit']}.")
    if g := summary.get("telemetry"):
        lines.append("")
        for dep, v in g.items():
            lines.append(f"GPU, {dep}: SM clock median {v['sm_mhz_median']} MHz (min "
                         f"{v['sm_mhz_min']}), max {v['temp_c_max']} °C, mean power "
                         f"{v['power_w_mean'] or 0:.0f} W, limit reasons {v['reasons'] or 'none'}.")
    lines += ["", "Verdict: " + ", ".join(f"{k}={v}" for k, v in summary["verdict"].items())]
    return "\n".join(lines) + "\n"


def reduce(root):
    root = Path(root)
    session = read(root / "session.json") if (root / "session.json").exists() else {}
    name = session.get("model", root.name)
    model = MODELS[name]
    trials = load_trials(root)
    recs = deployments(root)
    ratios = cells(trials)
    graph = graphs(recs, model)
    mem = memory(recs)
    det = determinism(root, trials)
    gsm = gsm8k(root)
    summary = dict(
        session=session, ratios=ratios, graphs=graph, memory=mem, determinism=det,
        agreement=agreement(root), timed_agreement=timed_agreement(trials), gsm8k=gsm,
        kernels=kernels(root), tactics=tactic_view(recs, trials),
        telemetry=telemetry_view(trials), jit_trials=jit_trials(trials),
        verdict=verdict(model, ratios, graph, mem, det, gsm, recs),
    )
    save(root / "trials.csv", trial_rows(trials))
    save(root / "ratios.csv", ratios)
    write(root / "summary.json", summary)
    (root / "summary.md").write_text(markdown(name, summary), encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    s = reduce(p.parse_args().root)
    print(s["verdict"])
