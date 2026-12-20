"""One paired diagnostic figure, drawn solely from the saved scores and learning curves."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import pandas as pd

BASE = Path(__file__).resolve().parent
FONT = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
             if f in font_manager.get_font_names()), "sans-serif")
ink, teal, orange, muted = "#172c40", "#007a79", "#bb511b", "#496378"
plt.rcParams.update({"font.family": FONT, "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#ccd8df",
                     "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted,
                     "axes.titlecolor": ink, "text.color": ink})
fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), sharey="row", sharex="row")
fig.subplots_adjust(left=.095, right=.97, top=.845, bottom=.115, wspace=.12, hspace=.62)
fig.text(.04, .946, "给回其他类别的逐窗分数后，学生学到了什么？", fontsize=18, weight="bold")
fig.text(.04, .901, "E 与 H 的真类概率相同。每点代表一名未见用户，六个种子平均。浅色区域表示预测变化更像教师，但分类下降。", color=muted)
for col, (ds, name) in enumerate([("USC", "USC-HAD"), ("MOT", "MotionSense")]):
    base = BASE / "results" / ds
    scores = pd.read_csv(base/"scores.csv.gz")
    panel = scores.query("endpoint=='selected' and role=='unseen'").groupby(["person","arm"])[["f1","cos"]].mean()
    diff = panel.xs("E", level="arm") - panel.xs("H", level="arm")
    x, y = diff.cos, diff.f1
    ax = axes[0,col]
    ax.axvline(0, color="#8096a4", lw=1)
    ax.axhline(0, color="#8096a4", lw=1)
    ax.scatter(x, y, color=teal, s=48, alpha=.84, edgecolor="white", zorder=3)
    n = ((x > 1e-9) & (y < -1e-9)).sum()
    ax.set_title(f"{name}     {n} / {len(diff)} 人落在浅色区域", loc="left", size=13, pad=10)
    ax.set_xlabel("E − H   ·   类内余弦相似度差")
    ax = axes[1,col]
    data = pd.read_csv(base/"learning.csv")
    for arm, color in [("E", teal), ("CE", orange)]:
        f = data[(data.arm == arm) & (data.epoch != "selected")]
        for key, style in [("train_nll", "--"), ("val_nll", "-")]:
            ax.plot(f.epoch.astype(int), f[key], style, color=color, lw=2.0, marker="o", ms=3.5)
    ax.set_xticks([5, 10, 15, 20, 25, 30])
    ax.grid(axis="y", color="#e8edf0")
    ax.set_xlabel("训练轮次")
axes[0,0].set_ylabel("E − H   ·   宏 F1 点")
axes[1,0].set_ylabel("负对数似然 NLL   ↓")
xmin, xmax = axes[0,0].get_xlim()
ymin, ymax = axes[0,0].get_ylim()
for ax in axes[0]:
    ax.fill_between([0,xmax], ymin, 0, color="#fceee3", zorder=-1)
    ax.set(xlim=(xmin,xmax), ylim=(ymin,ymax))
fig.text(.04, .452, "内层按人验证的过拟合检查", fontsize=16, weight="bold")
fig.legend([Line2D([], [], color=c, ls=s, lw=2) for c,s in
            [(teal,"-"),(orange,"-"),(muted,"--"),(muted,"-")]],
           ["精确蒸馏","硬标签","训练","留人验证"], ncol=4, loc="center right",
           bbox_to_anchor=(.98,.465), frameon=False)
fig.text(.04, .018, "上图用共同选轮的外部评价录制。下图只含拟合池，按内层验证人员、种子和外折等权平均。", color=muted, fontsize=10)
fig.savefig(BASE/"paired.png", dpi=145, facecolor="white")
