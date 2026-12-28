"""One offline decision figure from the paired dataset contrasts."""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
d = pd.read_csv(ROOT / "differences.csv").query("mode == 'tuned'").set_index(["left", "right"])
rows = [
    ("01   各方法独立选参，与经典 KD 比较", None, None),
    ("低剂量 KD", "Low", "KD"),
    ("常温 KD", "Temp1", "KD"),
    ("DKD", "DKD", "KD"),
    ("DIST", "DIST", "KD"),
    ("BTKD++", "BT", "KD"),
    ("固定 Mass", "Mass", "KD"),
    ("原 P2", "P2", "KD"),
    ("Signal", "Signal", "KD"),
    ("Residual", "Residual", "KD"),
    ("共享中心 Shared", "Shared", "KD"),
    ("凸锥 Cone", "Cone", "KD"),
    ("条件配对 Pair", "Pair", "KD"),
    ("02   同配置对照与实际选型", None, None),
    ("Signal − 固定 Mass", "Signal", "Mass"),
    ("共享中心 − 同档 P2", "Shared", "P2Match"),
    ("凸锥 − 同均值 P2", "Cone", "ReP2"),
    ("配对 − 同档无教师", "Pair", "ZeroMatch"),
    ("共享中心 − 固定 Mass", "Shared", "Mass"),
    ("数学候选池 − 参照池", "Math64", "Base64"),
]
chosen = d.loc[[(l, r) for _, l, r in rows if l]]
bound = max(1.0, np.ceil(np.abs(chosen[["lo", "hi"]].to_numpy()).max() * 2) / 2)
navy = "#122B42"
slate = "#546E80"
teal = "#006D62"
rust = "#AA462B"
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
fig = plt.figure(figsize=(14.8, 10.4), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 100), ylim=(0, 100))
ax.axis("off")


def label(x, y, s, color=navy, size=11, bold=False, align="left"):
    ax.text(
        x, y, s, ha=align, va="center", color=color, fontsize=size, weight="bold" if bold else "normal"
    )


label(3, 95.4, "同一批新用户，哪种蒸馏方法改善了首选识别？", size=21, bold=True)
label(3, 91.3, "逐人宏 F1 差值（点）    四库等权    112 人    6 个配对种子    正数表示左侧方法更好", slate, 12)
label(3, 86.7, "方法或比较", bold=True)
label(25, 86.7, "均值", bold=True, align="center")
label(44.5, 86.7, "四库差值及 95% 描述区间", bold=True, align="center")
cols = ["KU", "MOT", "WISDM", "AICOS"]
for j, t in enumerate(["KU-HAR", "MotionSense", "WISDM", "AICOS"]):
    label(66 + 8.9 * j, 86.7, t, size=10, bold=True, align="center")
pos = lambda val: 44.5 + 13.5 * val / bound
for v in np.linspace(-bound, bound, 5):
    ax.plot(
        [pos(v)] * 2,
        [10.8, 84.4],
        color="#8093A1" if not v else "#E1E8EC",
        lw=1.1 if not v else 0.8,
        zorder=0,
    )
    label(pos(v), 9.1, f"{v:g}", slate, 9, align="center")
for i, (name, l, r) in enumerate(rows):
    y = 82.5 - 3.69 * i
    if l is None:
        ax.add_patch(Rectangle((2.6, y - 1.65), 94.8, 3.3, color="#E9F0F4"))
        label(3.25, y, name, size=11, bold=True)
        continue
    t = d.loc[(l, r)]
    color = teal if t.F1 > 0 else rust
    label(3.2, y, name)
    label(25, y, f"{t.F1:+.3f}", color, 11, True, "center")
    ax.plot([pos(t.lo), pos(t.hi)], [y, y], lw=1.9, color=color, alpha=0.75)
    ax.plot(pos(t.F1), y, "o", ms=7, color=color, mec="white", mew=0.9)
    for j, c in enumerate(cols):
        v = t[c]
        x = 66 + 8.9 * j
        fill = teal if v > 0 else rust
        ax.add_patch(
            Rectangle(
                (x - 4.25, y - 1.7), 8.5, 3.4, facecolor=fill, alpha=0.04 + 0.2 * min(abs(v), 1.5) / 1.5
            )
        )
        label(x, y, f"{v:+.3f}", fill, 10, align="center")
label(3, 5.4, "区间按库内外折和种子配对重抽 12,000 次。各库单元格为该库单独的点估计。", slate, 10)
label(3, 2.8, "同档指沿用目标方法的训练强度和步数。两组选型池各含 64 个配置，按内层验证 F1 选出每个外折的方案。", slate, 10)
fig.savefig(ROOT / "comparison.png", dpi=150)
plt.close(fig)
