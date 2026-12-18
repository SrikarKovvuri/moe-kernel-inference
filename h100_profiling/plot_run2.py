"""Figures for run 2, from summary.json written by analyze_run2.

python -m h100_profiling.plot_run2 h100_profiling/results/run2
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"frost": "#2a9d8f", "colonels": "#e76f51", "colonels_tc": "#f4a261", "colonels_gemv": "#9b5de5",
          "cutedsl": "#577590", "cutedsl_fused_finalize": "#90be6d"}
LABELS = {"frost": "Frost (deterministic)", "colonels": "Colonels (as tuned)", "colonels_tc": "Colonels, tensor-core only",
          "colonels_gemv": "Colonels, GEMV only", "cutedsl": "CuTeDSL (vLLM default)",
          "cutedsl_fused_finalize": "CuTeDSL, fused finalize"}
SHAPES = ("olmoe", "qwen3", "qwen35", "mixtral", "dsv3")


def speedups(s, out):
    fig, axes = plt.subplots(1, len(SHAPES), figsize=(17, 3.6), sharey=True)
    for ax, shape in zip(axes, SHAPES):
        for arm in ("frost", "colonels", "colonels_tc"):
            rows = [p for p in s["pairs"] if p["shape"] == shape and p["arm"] == arm and p["base"] == "cutedsl"]
            if arm == "colonels_tc":
                rows = []
                for p in s["pairs"]:
                    if p["shape"] == shape and p["arm"] == "colonels_tc" and p["base"] == "colonels":
                        q = next((r for r in s["pairs"] if r["card"] == p["card"] and r["shape"] == shape
                                  and r["tokens"] == p["tokens"] and r["arm"] == "colonels"
                                  and r["base"] == "cutedsl"), None)
                        if q:
                            rows.append(dict(tokens=p["tokens"], event=p["event"] * q["event"]))
            ts = sorted({r["tokens"] for r in rows})
            if not ts:
                continue
            med = [statistics.median(r["event"] for r in rows if r["tokens"] == t) for t in ts]
            lo = [min(r["event"] for r in rows if r["tokens"] == t) for t in ts]
            hi = [max(r["event"] for r in rows if r["tokens"] == t) for t in ts]
            ax.plot(ts, med, "o-", color=COLORS[arm], label=LABELS[arm], lw=2)
            ax.fill_between(ts, lo, hi, color=COLORS[arm], alpha=0.18)
        ax.axhline(1.0, color="#888", lw=1)
        ax.axhline(1.05, color="#888", lw=1, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
        ax.set_title(shape)
        ax.set_xlabel("tokens")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("speedup over CuTeDSL\n(same card, event clock)")
    axes[0].set_ylim(0.5, 1.25)
    axes[-1].legend(loc="lower left", fontsize=8)
    fig.suptitle("Expert block on H100: median across cards (band = min to max card); dotted line = 1.05x acceptance")
    fig.tight_layout()
    fig.savefig(out / "speedup_vs_cutedsl.png", dpi=140)


def overlap(s, out):
    panels = [("olmoe", 8), ("qwen3", 8), ("qwen35", 8), ("qwen35", 16)]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.8))
    for ax, (shape, t) in zip(axes, panels):
        rows = [o for o in s["overlap"] if o["shape"] == shape and o["tokens"] == t]
        ds = sorted({o["distinct"] for o in rows})
        for arm in ("colonels", "colonels_gemv", "colonels_tc", "frost", "cutedsl_fused_finalize", "cutedsl"):
            pts = [(d, statistics.median(o["us"][arm] for o in rows if o["distinct"] == d and arm in o["us"]))
                   for d in ds if any(arm in o["us"] for o in rows if o["distinct"] == d)]
            if pts:
                ax.plot(*zip(*pts), "o-", color=COLORS[arm], label=LABELS[arm], lw=1.8, ms=4)
        floor = [(d, statistics.median(o["floor_us"] for o in rows if o["distinct"] == d)) for d in ds]
        ax.plot(*zip(*floor), "--", color="black", lw=1.2, label="read-once floor")
        ax.set_title(f"{shape}, {t} tokens ({t * 8} routes)")
        ax.set_xlabel("distinct experts in the batch")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("µs (event clock)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Controlled expert sharing: per-route kernels (GEMV, Frost) pay for routes; grouped kernels pay for distinct experts")
    fig.tight_layout()
    fig.savefig(out / "overlap_sweep.png", dpi=140)


def main():
    root = Path(sys.argv[1])
    s = json.loads((root / "summary.json").read_text())
    out = root / "figures"
    out.mkdir(exist_ok=True)
    speedups(s, out)
    overlap(s, out)
    print("wrote", *sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
