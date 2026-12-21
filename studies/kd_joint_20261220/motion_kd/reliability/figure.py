"""Compare window-level errors with paired whole-network interventions."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import pandas as pd

HERE = Path(__file__).resolve().parent
for name in ("msyh.ttc", "msyhbd.ttc"):
    path = Path("C:/Windows/Fonts") / name
    if path.exists():
        font_manager.fontManager.addfont(str(path))
ink, grey, warm, cool = "#17334B", "#486177", "#A44C24", "#006D71"
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 11,
                     "text.color": ink, "axes.unicode_minus": False})
votes = pd.read_csv(HERE/"results/votes.csv").query("pair == 'E-H'")
pairs = pd.read_csv(HERE/"results/pairs.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.65))
fig.subplots_adjust(left=.08, right=.96, top=.72, bottom=.24, wspace=.56)
fig.text(.045, .89, "越多教师选中同一个错误动作，完整蒸馏的准确率降幅越大", size=18, weight="bold")
fig.text(.045, .815, "MotionSense   /   24 人，4 折，6 个配对种子，等更新步数", color=grey)
a.set_title("A   加入逐窗非真类细节后的准确率变化", loc="left", weight="bold", pad=12)
b.set_title("B   干预前后的逐人宏 F1 差", loc="left", weight="bold", pad=12)
for label, color, offset, title in [("index", warm, -.14, "原评分窗"), ("other", cool, .14, "其他录制")]:
    data = votes[votes.view == label].sort_values("votes")
    yy = data.after_acc - data.before_acc
    a.bar(data.votes + 1.32*offset, yy, color=color, width=.31, label=title, zorder=2)
    for j, val in enumerate(yy):
        a.text(j+1.32*offset, min(val, 0)-.25 if val < -.5 else .27, f"{val:+.2f}",
               size=9, color=color, ha="center", va="top" if val < -.5 else "bottom")
    for i, key in enumerate(["W-E", "R-E", "Wm-Rm", "LS-CE"]):
        row = pairs[(pairs.view == label) & (pairs.pair == key)].iloc[0]
        y = i+offset
        mid = row["mean"]
        b.plot([row.lo, row.hi], [y, y], color=color, lw=1.8)
        b.plot(mid, y, "o", color=color, ms=6.5)
        b.text(2.12, y, f"{mid:+.3f}", va="center", ha="right", color=color, size=10)
a.set_xticks(range(4), ["0 位", "1 位", "2 位", "3 位"])
a.set_yticks([0, -2, -4, -6, -8], ["0", "-2", "-4", "-6", "-8"])
a.set_ylim(-8.85, 1.4)
a.set_xlabel("选中同一错误动作的最大教师数", color=grey, labelpad=6)
a.set_ylabel("准确率差（百分点）", color=grey)
a.axhline(0, color=grey, lw=.9)
a.grid(axis="y", color="#E0E9EE")
b.set_ylim(3.6, -.6)
b.set_xlim(-1.04, 2.15)
b.set_yticks(range(4), ["只削弱判错窗", "只削弱判对窗", "等量削弱\n判错窗减判对窗", "标签平滑减硬标签"])
b.set_xticks([-1, -.5, 0, .5, 1, 1.5])
b.set_xlabel("宏 F1 差（点）", color=grey, labelpad=6)
b.grid(axis="x", color="#E0E9EE")
b.axvline(0, color=grey, lw=.9)
for ax in (a, b):
    ax.tick_params(length=0, pad=6, labelcolor=grey, labelsize=10)
    ax.spines[:].set_visible(False)
fig.legend(*a.get_legend_handles_labels(), ncol=2, loc="upper right",
           bbox_to_anchor=(.97,.87), frameon=False)
fig.text(.045, .046, "A 按窗口统计，教师来自同一次交叉打分。B 前两项与完整蒸馏相比，横线为固定模型和分折下按人配对重抽的 95% 描述区间。", color=grey, size=10)
fig.savefig(HERE/"evidence.png", dpi=165)
