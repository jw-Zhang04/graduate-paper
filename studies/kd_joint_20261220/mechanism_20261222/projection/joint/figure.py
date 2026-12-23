"""Draw the training/held-out comparison from the two public result tables."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
order = ["MOT", "WISDM", "KU", "AICOS", "strong", "deep"]
names = ["MotionSense", "WISDM", "KU-HAR", "AICOS-HAR", "MotionSense", "WISDM"]
geo = pd.read_csv(root / "ordinal/geometry.csv").set_index("panel").loc[order]
f = pd.read_csv(root / "effects.csv").query("metric=='F1' and comparison=='P2-J'").set_index("panel").loc[order]
ink, gray = "#142a40", "#485e73"
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 12,
                     "text.color": ink, "xtick.color": gray, "axes.unicode_minus": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.9))
fig.subplots_adjust(left=.224, right=.91, wspace=.18, top=.78, bottom=.185)
fig.text(.035, .91, "窗口难度排序发生变化，保留原来的相对赔率能提高宏 F1 吗？", fontsize=19, weight="bold")
fig.text(.035, .85, "J 对齐每个人做每个动作的平均标签。P2 还保留组内各窗非真类总量对真类的相对赔率。", color=gray)
for ax, title, limit, ticks in [(a, "训练  /  J 颠倒难度的窗口对占比", (0,25), [0,5,10,15,20]),
                                (b, "留人  /  宏 F1 差值 P2 − J（点）", (-1.33,1.33), [-1,-.5,0,.5,1])]:
    ax.set(xlim=limit, ylim=(-.6,5.7), yticks=[], xticks=ticks)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=13, color=ink, pad=10)
    ax.grid(axis="x", color="#e1e9ee", linewidth=.85)
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.axhline(1.5, color="#cbdae1", lw=1)
    ax.set_axisbelow(True)
a.set_xticklabels([str(i)+"%" for i in [0,5,10,15,20]])
b.axvline(0, color="#657888", lw=1.1)
for i, name in enumerate(names):
    color = "#087d74" if i < 4 else "#5755a6"
    y = 5-i
    a.text(-.63, y, "树教师" if i<4 else "深度教师", color=color, transform=a.get_yaxis_transform(), va="center")
    a.text(-.40, y, name, transform=a.get_yaxis_transform(), va="center")
    rate = geo.reversal_pct.iloc[i]
    a.barh(y, rate, color=color, height=.38)
    a.text(rate+.5, y, f"{rate:.1f}%", va="center", color=color, fontsize=11)
    row = f.iloc[i]
    b.errorbar(row["mean"], y, xerr=[[row["mean"]-row.lo],[row.hi-row["mean"]]],
               color=color, fmt="o", capsize=4, lw=1.6, ms=7)
    b.text(1.02, y, f'{row["mean"]:+.3f}', transform=b.get_yaxis_transform(), va="center", color=color)
fig.text(.035, .061, "左图仅比较同人同动作且教师判断有差异的呈现对。右图横线为人员与种子配对重抽的描述性 95% 区间。", fontsize=11, color=gray)
fig.savefig(root / "comparison.png", dpi=145)
