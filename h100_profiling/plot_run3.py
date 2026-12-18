"""Figure for run 3, from summary.json written by analyze_run3.

python -m h100_profiling.plot_run3 h100_profiling/results/run3
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"frost": "#2a9d8f", "cutlass": "#e76f51", "triton_shipped": "#9b5de5"}
LABELS = {"frost": "Frost", "cutlass": "FlashInfer CUTLASS", "triton_shipped": "Triton (shipped)"}
SHAPES = ("olmoe", "qwen3", "qwen35")


def speedups(s, out):
    fig, axes = plt.subplots(1, len(SHAPES), figsize=(15, 3.8), sharey=True)
    for ax, shape in zip(axes, SHAPES):
        rows = sorted((r for r in s["absolute"] if r["shape"] == shape), key=lambda r: r["tokens"])
        cut = s["cutoffs"][shape]
        ax.axvspan(0.8, cut + 0.4, color=COLORS["frost"], alpha=0.10, lw=0)
        for arm in ("frost", "cutlass", "triton_shipped"):
            pts = [(r["tokens"], r["cutedsl"] / r[arm]) for r in rows if r.get(arm)]
            ax.plot(*zip(*pts), "o-", color=COLORS[arm], label=LABELS[arm], lw=2, ms=4)
        ax.axhline(1.0, color="#888", lw=1)
        ax.axhline(1.05, color="#888", lw=1, ls=":")
        ax.set_xscale("log", base=2)
        ticks = [1, 4, 16, 64, 256, 1024, 8192]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_title(f"{shape} (Frost cutoff {cut})")
        ax.set_xlabel("tokens")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("speedup over CuTeDSL\n(vLLM default, event clock)")
    axes[0].set_ylim(0.6, 1.3)
    axes[-1].legend(loc="lower left", fontsize=8)
    fig.suptitle("Expert block on one H100, FlashInfer 0.7.6.post1: shaded = batches the flashinfer_frost backend "
                 "sends to Frost; CUTLASS runs the rest")
    fig.tight_layout()
    fig.savefig(out / "speedup_vs_cutedsl.png", dpi=140)


def main():
    root = Path(sys.argv[1])
    s = json.loads((root / "summary.json").read_text())
    out = root / "figures"
    out.mkdir(exist_ok=True)
    speedups(s, out)
    print("wrote", *sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
