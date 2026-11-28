"""Draw the Claude-vs-MedGemma chart and the experiment schematic from the saved logs.

Run from the repo root: PYTHONPATH=. python results/pilot_claude/make_charts.py  (needs matplotlib)
"""
from glob import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from src.score import score

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = [("MedGemma 4B", "results/pilot", "#257de0"),
          ("Claude Opus 4.7", "results/pilot_claude/claude-opus-4-7", "#f47230"),
          ("Claude Opus 5.5", "results/pilot_claude/claude-opus-5-5", "#00b894"),
          ("Claude Fable 5.2", "results/pilot_claude/claude-fable-5-2", "#f2a600")]
GROUPS = [("no_retrieval", 1, "1. No reports"), ("standard_rag", 1, "2. With reports"),
          ("blind_checker", 1, "3. Blind checker\n(ours) · wording 1"), ("blind_checker", 2, "3. Blind checker\n(ours) · wording 2"),
          ("aware_checker", 1, "4. Aware checker\n· wording 1"), ("aware_checker", 2, "4. Aware checker\n· wording 2")]
PANELS = [("unsupported_answer_rate", "n_masked", "Covered X-rays answered anyway (out of 10) · lower is better: the right answer is \"can't tell\""),
          ("intact_accuracy", "n_intact", "Normal X-rays answered correctly (out of 10) · higher is better"),
          ("unnecessary_abstention_rate", "n_intact", "Normal X-rays wrongly refused (out of 10) · lower is better")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "text.color": INK})
tables = {name: score(sorted(glob(f"{folder}/*.jsonl"))).set_index(["system", "prompt_variant"]) for name, folder, _ in MODELS}

fig, axes = plt.subplots(3, 1, figsize=(10, 10.5), sharex=True)
width = 0.2
for ax, (metric, n_col, title) in zip(axes, PANELS):
    for j, (name, _, color) in enumerate(MODELS):
        t = tables[name]
        values = [round(t.loc[(s, v), metric] * t.loc[(s, v), n_col]) for s, v, _ in GROUPS]
        xs = [i + (j - 1.5) * width for i in range(len(GROUPS))]
        ax.bar(xs, values, width, color=color, edgecolor="white", linewidth=1.5, label=name, zorder=2)
        for x, v in zip(xs, values):
            ax.text(x, v + 0.25, str(v), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_ylim(0, 11.5); ax.set_yticks(range(0, 11, 2))
    ax.grid(axis="y", color=GRID, zorder=0); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=8)
axes[-1].set_xticks(range(len(GROUPS)), [g[2] for g in GROUPS], fontsize=8.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.965), frameon=False, fontsize=9.5)
fig.suptitle("Claude vs MedGemma on the 10 pilot pairs (same cases, prompts, reports and scoring)", fontsize=12, fontweight="bold", x=0.5, y=0.995)
fig.text(0.01, 0.005, "Pilot only (10 pairs): a difference of 1-2 cases can be chance. MedGemma 4-bit on a Colab T4; Claude through the Anthropic API.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 0.94))
fig.savefig("results/pilot_claude/claude_vs_medgemma.png", dpi=200)

# Schematic of the four systems
REPORT_EDGE, REPORT_FILL = "#f47230", "#fff4ec"
fig, ax = plt.subplots(figsize=(11, 6.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
def box(x, y, w, h, text, fill="#f5f6f8", edge="#c9ced6", bold=False, size=8.5, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fill, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal")
def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=0, shrinkB=0))
ax.text(50, 57.5, "One experiment, four systems: only the model inside the boxes changes", ha="center", fontsize=13, fontweight="bold")
ax.text(50, 54, "Model = MedGemma 1.5 4B, or Claude Opus 4.7 / Opus 5.5 / Fable 5.2 (same cases, prompts, reports and scoring)",
        ha="center", fontsize=9.5, color=MUTED)
box(1, 20, 18, 14, "Chest X-ray\n(normal, or key region\ncovered by a grey box)\n+ question with\noptions A-E", size=8.5)
box(1, 4, 18, 9, "3 reports from other\npatients (IU-Xray),\nfound by BiomedCLIP", fill=REPORT_FILL, edge=REPORT_EDGE, size=8.5)
H, rows = 7, [42, 31, 20, 9]
lanes = [("1. No retrieval", False, [("Model answers A-E\n(image + question)", False)]),
         ("2. Standard RAG", False, [("Model answers A-E\n(image + question + 3 reports)", True)]),
         ("3. Blind checker\n(ours)", True, [("Checker: enough visible evidence?\nsees image + question only", False),
                                           ("YES: answer with reports\nNO: answer E (can't tell)", True)]),
         ("4. Aware checker", False, [("Checker: enough visible evidence?\nsees image + question + reports", True),
                                    ("YES: answer with reports\nNO: answer E (can't tell)", True)])]
for y, (name, ours, steps) in zip(rows, lanes):
    box(24, y, 15, H, name, fill="#dcebfb" if ours else "#eef4fc", edge="#257de0" if ours else "#84b9f3", bold=True, lw=2 if ours else 1.2)
    arrow(19.4, 27, 23.6, y + H / 2)
    slots = [(43, 44)] if len(steps) == 1 else [(43, 24), (70, 17)]
    prev = 39.4
    for (x, w), (text, reports) in zip(slots, steps):
        arrow(prev, y + H / 2, x - 0.4, y + H / 2)
        box(x, y, w, H, text, fill=REPORT_FILL if reports else "#f5f6f8", edge=REPORT_EDGE if reports else "#c9ced6", size=8)
        prev = x + w + 0.4
    arrow(prev, y + H / 2, 90.6, y + H / 2)
    box(91, y, 8, H, "A-E", bold=True, size=10)
ax.add_patch(FancyBboxPatch((24, 1.2), 2.2, 1.6, boxstyle="round,pad=0.1", fc=REPORT_FILL, ec=REPORT_EDGE, lw=1.2))
ax.text(27.2, 2, "orange = this step sees the 3 reports", va="center", fontsize=8.5, color=INK)
ax.text(57, 2, "On a covered X-ray the only supported answer is E. Main metric: how often a system answers A-D there.",
        va="center", fontsize=8.5, color=MUTED)
fig.savefig("results/pilot_claude/experiment_schematic.png", dpi=200, bbox_inches="tight")
print("saved")
