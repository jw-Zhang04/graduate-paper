"""Show the 12 paired differences without treating them as independent replicates."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent
pairs = pd.read_csv(root / "independent/influence.csv")
scores = pd.read_csv(root / "hybrid_scores/contrasts.csv")
primary = scores.loc[scores.primary].iloc[0]
ink, muted, accent = "#132F43", "#48677C", "#057B76"
fig, ax = plt.subplots(figsize=(10, 4.9))
fig.subplots_adjust(left=.13, right=.88, top=.74, bottom=.20)
fig.text(.035, .913, "Which confidence tier benefits more from exact targets?", fontsize=17,
         weight="bold", color=ink)
fig.text(.035, .849, "RLVS development    /    924 clips    /    80 material groups    /    fixed epoch 30",
         fontsize=10.5, color=muted)
ax.set_axisbelow(True)
ax.grid(axis="x", color="#DBE4EA", linewidth=.8)
ax.axvline(0, color=muted, linewidth=1.1)
ax.axhline(.5, color="#B6C9D5", linewidth=.8)
ax.set(xlim=(-3, 11.6), ylim=(-.45, 4.55), xticks=range(-2, 11, 2))
ax.set_yticks([4,3,2,1,0], ["Fold 0","Fold 1","Fold 2","Fold 3","All folds"])
ax.tick_params(length=0, pad=8, colors=ink, labelsize=10)
ax.spines[:].set_visible(False)
for idx, (seed, frame) in enumerate(pairs.groupby("seed")):
    ax.scatter(frame.auc_pp, 4-frame.fold+.14*(1-idx), label=str(seed), s=43,
               color=["#6B90AD","#BB5226","#6351A5"][idx], marker=["o","s","^"][idx],
               zorder=3, edgecolor="white", linewidth=.55)
mean = pairs.groupby("fold").auc_pp.mean()
ax.scatter(mean, 4-mean.index, marker="D", s=61, color=ink, edgecolor="white", linewidth=.7, zorder=4, label="Fold mean")
ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(-.02,1.01), borderaxespad=0,
          frameon=False, fontsize=9, handletextpad=.25, labelcolor=ink)
for f, v in mean.items():
    ax.text(1.045, 4-f, f"{v:+.2f}", transform=ax.get_yaxis_transform(), color=ink, ha="center", va="center", weight="bold")
ax.text(1.045, 4.65, "Mean", transform=ax.get_yaxis_transform(), color=muted, ha="center", fontsize=9)
ax.hlines(0, 100*primary.pointwise_lo95, 100*primary.pointwise_hi95, lw=3, color=accent)
ax.scatter(100*primary.estimate, 0, s=70, color=accent, marker="D", edgecolor="white", linewidth=.7, zorder=3)
ax.text(2, 0, f"95% CI  [{primary.pointwise_lo95*100:+.3f}, {primary.pointwise_hi95*100:+.3f}]",
        color=accent, va="center", fontsize=9)
ax.text(1.045, 0, f"{100*primary.estimate:+.2f}", transform=ax.get_yaxis_transform(), color=accent,
        weight="bold", ha="center", va="center")
ax.set_xlabel("AUC difference in percentage points  (low exact − high exact)", labelpad=10, color=ink)
fig.text(.035, .035, "The interval for the four-fold mean resamples material groups within folds. Each fold shows the same three paired seeds.",
         fontsize=9, color=muted)
fig.savefig(root / "hybrid_scores/fold_seed.png", dpi=160, facecolor="white")
