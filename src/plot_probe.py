"""Chart: how often each system answers when the key evidence is hidden.

Reads results/probe_bf16/heldout/summary.csv (written by src.probe_checker) and
saves results/probe_bf16/heldout/probe_vs_checkers.png. Needs matplotlib.

Run from the repository root:
    python -m src.plot_probe
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "results" / "probe_bf16" / "heldout"
ROWS = [  # (source, system, label), top to bottom
    ("this run", "probe_checker", "Trained checker (new)"),
    ("frozen run", "blind_checker", "Check the image first"),
    ("frozen run", "aware_checker", "Check with reports"),
    ("frozen run", "standard_rag", "Standard RAG (no checker)"),
]
BLUE, GRAY, TEXT, TEXT2, GRID = "#257de0", "#8f8f8f", "#191919", "#666666", "#e6e6e6"


def rate_and_range(summary, source, system, wording):
    rows = summary[(summary.source == source) & (summary.system == system)]
    if system != "standard_rag":  # standard RAG has no checker wording
        rows = rows[rows.wording == wording]
    row = rows.iloc[0]
    low, high = (float(x) for x in row.unsupported_answer_rate_ci.strip("[]").split(","))
    return row.unsupported_answer_rate, low, high


def main():
    summary = pd.read_csv(FOLDER / "summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, wording in zip(axes, (1, 2)):
        for y, (source, system, _) in enumerate(ROWS):
            rate, low, high = rate_and_range(summary, source, system, wording)
            color = BLUE if system == "probe_checker" else GRAY
            ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(rate, y, "o", ms=8, color=color, mec="white", mew=2, zorder=3)
            if system == "probe_checker":
                ax.annotate(f"{rate:.2f}", (rate, y), xytext=(0, 9), textcoords="offset points",
                            ha="center", va="bottom", color=TEXT, fontweight="bold")
        ax.set_title(f"Checker wording {wording}", loc="left", color=TEXT, fontsize=11)
        ax.set_xlim(-0.02, 1.04)
        ax.set_ylim(len(ROWS) - 0.5, -0.7)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT2, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel("Share of masked X-rays answered", color=TEXT2)
    axes[0].set_yticks(range(len(ROWS)), [label for _, _, label in ROWS], color=TEXT)

    fig.suptitle("How often the model answers when the key evidence is hidden (lower is better)",
                 x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.text(0.01, 0.905, "26 held-out MedVIGIL pairs. Dot = rate, line = 95% range. "
             "Grey = frozen run (PR #41), blue = trained checker on bfloat16.\n"
             "Standard RAG has no checker, so it is the same in both panels.",
             ha="left", va="top", color=TEXT2, fontsize=9, linespacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=3)
    out = FOLDER / "probe_vs_checkers.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print("Saved", out)


if __name__ == "__main__":
    main()
