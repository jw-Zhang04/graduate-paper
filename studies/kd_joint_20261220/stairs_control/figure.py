"""Manuscript figure from saved contrasts, without any model fitting."""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results"
plt.rcParams.update(
    {"font.family": "Microsoft YaHei", "font.size": 10, "pdf.fonttype": 42, "axes.unicode_minus": False}
)
ink = "#142f45"
muted = "#496478"
rule = "#d8e2e6"
palette = [("deep", "深度教师", "#006b64", "o"), ("tree", "树教师", "#af4a20", "D")]
labels = [
    ("O − G", "恢复非楼梯窗的正向差异"),
    ("A − G", "只改楼梯相对其他非真类的概率"),
    ("F − G", "固定楼梯概率，改其余三项比例"),
    ("R − F", "等幅原方向减固定楼梯列"),
    ("O", "原方向下，真实配对减置换"),
    ("F", "固定楼梯列，真实配对减置换"),
]


def values(teacher, pockets):
    dest = ROOT / "pockets" if pockets else ROOT / f"runs/{teacher}50"
    tbl = pd.read_csv(dest / "contrasts.csv")
    sel = tbl[(tbl.teacher == teacher) & (tbl.metric == "stairs")].set_index("pair")
    out = [sel.loc[key] for key in ("O-G", "A-G", "F-G", "R-F")]
    for name in ("correspondence", "fixed_correspondence"):
        file = "pocket_contrasts.csv" if pockets else "contrasts.csv"
        t = pd.read_csv(ROOT / name / file)
        if not pockets:
            t = t[t.metric == "stairs"]
        out.append(t[(t.pair == "real-shuffle") & (t.teacher == teacher)].iloc[0])
    return out


def line(x0, x1, y):
    fig.add_artist(Line2D([x0, x1], [y, y], color=rule, linewidth=0.8, transform=fig.transFigure))


fig = plt.figure(figsize=(13.25, 7.15), facecolor="white")
fig.text(0.031, 0.936, "非楼梯训练窗的监督如何改变楼梯识别？", fontsize=19, weight="bold", color=ink)
fig.text(0.032, 0.879, "留出人员楼梯召回差，单位为百分点。负值表示前者较低。点为均值，横线为 95% 配对描述区间。", fontsize=10.8, color=muted)
legend = [
    Line2D([], [], linestyle="none", marker=s, color=c, label=l, markersize=7) for _, l, c, s in palette
]
fig.legend(
    handles=legend,
    loc="upper right",
    bbox_to_anchor=(0.977, 0.981),
    frameon=False,
    ncol=2,
    fontsize=11,
    labelcolor=ink,
    handletextpad=0.4,
    columnspacing=1.5,
)
line(0.032, 0.97, 0.841)
y0 = 0.19
dy = 0.59
centers = [5, 4, 3, 2, 0.8, -0.2]


def pos(y):
    return y0 + (y + 0.7) * dy / 6.2


fig.text(0.032, 0.793, "比较条件", color=ink, weight="bold", fontsize=12)
for (code, label), y in zip(labels, centers):
    fig.text(0.032, pos(y), code, va="center", color=muted, weight="bold", fontsize=10)
    fig.text(0.087, pos(y), label, va="center", color=ink, fontsize=10.4)
for y in [4.5, 3.5, 2.5, 1.4, 0.3]:
    line(0.032, 0.97, pos(y))
for i, (x, label) in enumerate([(0.327, "WISDM   ·   48 人"), (0.667, "独立手机录制   ·   10 人")]):
    ax = fig.add_axes([x, y0, 0.242, dy])
    fig.text(x, 0.793, label, fontsize=12, weight="bold", color=ink)
    fig.text(x + 0.287, 0.793, "均值", fontsize=10, ha="right", color=muted)
    ax.set(ylim=(-0.7, 5.5), xlim=(-3.65, 0.95), xticks=[-3, -2, -1, 0], yticks=[])
    ax.tick_params(length=0, pad=5, colors=muted, labelsize=9.5)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e4eaef", lw=0.75)
    ax.axvline(0, c="#667d8b", lw=0.95)
    ax.set_facecolor("none")
    for j, (teacher, _, color, marker) in enumerate(palette):
        for row, y in zip(values(teacher, bool(i)), centers):
            assert row.low > -3.65 and row.high < 0.95
            height = y + (0.144 if j == 0 else -0.144)
            ax.hlines(height, row.low, row.high, color=color, lw=1.7)
            ax.scatter(
                row["mean"],
                height,
                s=40 if j == 0 else 31,
                marker=marker,
                color=color,
                edgecolors="white",
                lw=0.65,
                zorder=4,
            )
            fig.text(
                x + 0.287,
                pos(height),
                f'{row["mean"]:+.3f}'.replace("-", "−"),
                va="center",
                ha="right",
                color=color,
                fontsize=9.4,
            )
line(0.032, 0.97, 0.136)
fig.text(
    0.032,
    0.088,
    "四个训练折、六个种子，T = 2，软权重 50%。各教师内前 300 步相同，后 300 步楼梯训练窗均用 G。独立录制只评估冻结模型。",
    color=muted,
    fontsize=9.5,
)
fig.text(0.032, 0.045, "换人比较在同一评分折和动作内匹配各输出的改动量，必要时双方一同缩小。外部两项配对比较均为事后追问，最后一行是追加的交叉检验。", color=muted, fontsize=9.5)
for suffix in ("png", "pdf"):
    fig.savefig(ROOT / f"stairs.{suffix}", dpi=170)
