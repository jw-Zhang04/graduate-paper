"""Produce a two-panel English figure using the archived development point estimates."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent / "results"
navy, grey, teal, gold = "#142F45", "#547083", "#087A74", "#A64E24"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": navy,
                     "axes.labelcolor": navy, "xtick.color": grey, "ytick.color": navy,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.55), gridspec_kw={"width_ratios": [1.12, 1]})
fig.subplots_adjust(left=.145, right=.96, bottom=.22, top=.75, wspace=.48)
for ax in (a, b):
    ax.grid(axis="x", color="#E2E8EB", linewidth=.85, zorder=0)
    ax.axvline(0, color=grey, lw=1.05, zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)

data = pd.read_csv(OUT / "ce_baselines.csv").query("source == 'rlvs_dev'")
selection = ["shuffle", "tier", "rank", "mean", "kd"]
for metric, dy, color, marker in [("auc", .16, teal, "o"), ("f1_pp", -.16, gold, "s")]:
    rows = data.loc[data.metric.eq(metric)].set_index("family").loc[selection]
    y = np.arange(4, -1, -1) + dy
    a.hlines(y, rows.lo, rows.hi, lw=1.9, color=color)
    a.scatter(rows.delta_vs_ce, y, marker=marker, s=50, color=color, zorder=3,
              linewidth=.7, edgecolor="white")
a.set_yticks(np.arange(4,-1,-1), ["Within class", "Within tier", "Student order", "Tier mean", "Exact pairing"])
a.set(xlim=(-2.8, 2.9), ylim=(-.52, 4.55))
a.set_xlabel("Difference from hard-label training (points)", labelpad=10)
a.set_title("A    Student outcomes", loc="left", fontweight="bold", fontsize=13, pad=33)
a.legend(handles=[Line2D([], [], color=c, marker=m, label=l) for c, m, l in
                  [(teal, "o", "ROC-AUC"), (gold, "s", "Macro-F1")]],
         loc="lower left", ncol=2, frameon=False, bbox_to_anchor=(-.027, .99), borderaxespad=0, fontsize=9)

f = pd.read_csv(OUT / "stability_folds.csv").query("source == 'rlvs_dev' and metric == 'cross_gap'")
for idx, key in enumerate(["kd-mean", "kd-rank", "rank-mean"]):
    z = f[f.contrast.eq(key)].sort_values("fold").point.to_numpy()
    y = 2 - idx
    b.hlines(y, z.min(), z.max(), color="#C7D5DB", lw=1.6)
    b.scatter(z, y + np.array([.105, .035, -.035, -.105]), s=39, edgecolor="white",
              linewidth=.5, color="#7495AB", zorder=3)
    b.scatter([z.mean()], [y], marker="D", s=65, color=navy, edgecolor="white", linewidth=.7, zorder=4)
    b.text(z.mean(), y+.23, f"{z.mean():+.2f}", ha="center", va="center", fontsize=10, fontweight="bold")
b.set_yticks([2, 1, 0], ["Exact − mean", "Exact − order", "Order − mean"])
b.set(xlim=(-9.3, 9.3), ylim=(-.48, 2.56), xticks=[-8, -4, 0, 4, 8])
b.set_xlabel("AUC gain on misordered pairs minus gain on ordered pairs", fontsize=9, labelpad=11)
b.set_title("B    Difficulty from a different CE seed", loc="left", fontweight="bold", fontsize=13, pad=33)
b.legend(handles=[Line2D([], [], color=c, marker=m, ls="", label=l) for c, m, l in
                  [("#7495AB", "o", "Fold"), (navy, "D", "Four-fold mean")]],
         loc="lower left", ncol=2, frameon=False, bbox_to_anchor=(-.025, .99), borderaxespad=0, fontsize=9)
fig.text(.035, .933, "Teacher targets and student ranking", fontsize=18, fontweight="bold")
fig.text(.035, .878, "RLVS development   /   924 clips   /   80 material groups   /   four folds   /   epoch 30", fontsize=11, color=grey)
fig.text(.035, .072, "A   Bars show pointwise 95% paired group-bootstrap intervals conditional on the fitted models.", color=grey, fontsize=9)
fig.text(.035, .029, "B   Each pair contains opposite labels. Difficulty uses a hard-label model with a different seed from the two students being compared.", color=grey, fontsize=9)
fig.savefig(OUT / "evidence.png", dpi=150, facecolor="white")
