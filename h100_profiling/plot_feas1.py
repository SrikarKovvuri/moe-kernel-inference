"""Figure for the shared-weight feasibility run, from summary.json written by analyze_feas1.

python -m h100_profiling.plot_feas1 h100_profiling/results/feas1
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"frost": "#264653", "frost_il": "#e76f51"}
LABELS = {"frost": "Frost, own canonical copy", "frost_il": "Frost on CuTeDSL's weights"}
SHAPES = ("olmoe", "qwen3", "qwen35")


def speedups(s, out):
    fig, axes = plt.subplots(1, len(SHAPES), figsize=(15, 3.8), sharey=True)
    for ax, shape in zip(axes, SHAPES):
        for arm, style in (("frost", "o-"), ("frost_il", "s--")):
            pts = sorted((c["tokens"], c["event"]) for c in s["vs_cutedsl"]
                         if c["shape"] == shape and c["arm"] == arm)
            ax.plot(*zip(*pts), style, color=COLORS[arm], label=LABELS[arm], lw=2, ms=5)
        ax.axhline(1.0, color="#888", lw=1)
        ax.axhline(1.05, color="#888", lw=1, ls=":")
        ax.set_xticks([t for t, _ in pts])
        ax.set_title(shape)
        ax.set_xlabel("tokens")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("speedup over CuTeDSL\n(median group ratio, event clock)")
    axes[0].set_ylim(0.75, 1.25)
    axes[-1].legend(loc="lower left", fontsize=8)
    fig.suptitle("Expert block on one H100, FlashInfer 0.7.6.post1 + gated_weight_group_size patch "
                 "(dotted = 1.05 acceptance line)")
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
