"""Fig. 2: held-out loss difference vs. Arm B, read from results/full_run."""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "full_run"
ARMS = {"C": "C (DEITA)", "D": "D (Quality)", "E": "E (Score-only)", "F": "F (IFD)"}

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8,
    "xtick.labelsize": 7.5,
    "legend.fontsize": 7.5,
})


def load(name, low, high):
    with open(RESULTS / name, newline="") as f:
        rows = {r["model"]: r for r in csv.DictReader(f) if r["ref"] == "B"}
    return np.array([[float(rows[a][k]) for k in ("loss_diff", low, high)] for a in ARMS])


all_rows = load("heldout_two_sided.csv", "loss_ci_low", "loss_ci_high")
non_code = load("heldout_noncode_two_sided.csv", "ci_low", "ci_high")

fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
y = np.arange(len(ARMS))[::-1]
ax.xaxis.grid(True, linestyle=":", color="#E5E5E5", linewidth=0.5)
ax.set_axisbelow(True)
ax.axvline(0, color="#222222", linestyle="--", linewidth=0.8)
ax.text(0.001, 3.45, "Random (Arm B)", va="center", fontsize=7, fontstyle="italic", color="#222222")

for data, dy, marker, color, fill, label in (
    (all_rows, 0.12, "o", "#6E2A2A", "#6E2A2A", "All rows (n = 470)"),
    (non_code, -0.12, "s", "#6B7042", "white", "Non-code rows (n = 400)"),
):
    mean, low, high = data.T
    print(label, dict(zip(ARMS, data.tolist())))
    ax.errorbar(mean, y + dy, xerr=[mean - low, high - mean], fmt=marker, color=color,
                mfc=fill, markersize=3.8, capsize=2.5, elinewidth=0.9, label=label)

ax.set(xlim=(-0.005, 0.072), ylim=(-0.5, 3.65), yticks=y, yticklabels=ARMS.values())
ax.set_xlabel("Difference in held-out loss vs. Arm B (lower is better)")
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set(color="#222222", linewidth=0.6)
ax.tick_params(colors="#222222", width=0.6, length=2.5)
fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False,
           handletextpad=0.3, columnspacing=1.2)

fig.savefig(HERE / "forest_plot.pdf", metadata={"Author": None, "Creator": None})
fig.savefig(HERE / "forest_plot.png", dpi=600)
