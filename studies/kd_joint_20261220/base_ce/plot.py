"""Replot validation loss and held-person changes using the saved tables."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
names = {"USC":"USC-HAD", "MOT":"MotionSense", "REALDISP":"REALDISP",
         "PAMAP2":"PAMAP2", "UTD":"UTD-MHAD"}
ink, teal, rust = "#1B3446", "#007E72", "#B34B35"
mpl.rcParams.update({"font.family":["Microsoft YaHei", "DejaVu Sans"], "text.color":ink,
                     "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                     "axes.edgecolor":"#CDD9DF", "xtick.color":ink, "ytick.color":ink})
fig, ax = plt.subplots(2, 5, figsize=(13, 5.9), sharey="row", height_ratios=[1, 1])
fig.subplots_adjust(left=.061, right=.98, top=.825, bottom=.105, hspace=.71, wspace=.17)
fig.text(.038, .943, "按人验证的损失", size=14, weight="bold")
fig.text(.038, .462, "换人后，宏 F1 比原 CNN 训练 30 轮提高多少？", size=14, weight="bold")
fig.text(.966, .466, "每条代表一人，先平均种子，再按增量排序", ha="right", size=10)
for j, (ds, name) in enumerate(names.items()):
    d = base / "results" / ds
    curves = pd.read_csv(d/"curves.csv").query("h == -1")
    pick = pd.read_csv(d/"selection.csv").query("h == -1").iloc[0]
    a, b = ax[:, j]
    for arm, color, label in [("plain","#65768E","原 CNN"), ("regular","#CA883B","原 CNN 加正则和增强"),
                              ("motion",teal,"三层 CNN 加模长特征")]:
        v = curves[curves.arm==arm]
        a.plot(v.epoch, v.val_nll, color=color, lw=2, label=label)
    a.scatter(pick.epoch, pick.val_nll, c=ink, edgecolors="white", s=48, zorder=4, label="全员重训练所选轮次")
    a.set_title(name, weight="bold", fontsize=12, pad=9)
    cap = curves.epoch.max()
    a.set_xticks([5, cap//3, 2*cap//3, cap], ["5", str(cap//3), str(2*cap//3), f"{cap} 轮"])
    p = pd.read_csv(d/"people.csv").query("role == 'new'").pivot(index="person",columns="run",values="f1")
    diff = np.sort((p.chosen-p.old30).to_numpy())
    b.axhline(0, color=ink, lw=.7)
    b.bar(np.arange(len(p)), diff, color=np.where(diff>=0, teal, rust), width=.83)
    b.set_xticks([])
    b.set_title(f"均值 {diff.mean():+.2f}    ·    {(diff>0).sum()}/{len(p)} 人提高", fontsize=10, pad=7)
    for panel in (a, b):
        panel.tick_params(length=0, labelsize=9, pad=5)
        panel.grid(axis="y", color="#E3E9ED")
        panel.set_axisbelow(True)
ax[0,0].set_ylabel("NLL  越低越好")
ax[1,0].set_ylabel("宏 F1 变化（点）")
fig.legend(*ax[0,0].get_legend_handles_labels(), loc="upper right", ncol=4, frameon=False,
           bbox_to_anchor=(.99,.998), fontsize=10)
fig.text(.038,.027, "上图使用内层验证人汇总曲线。下图只用各外折独立选型后对未见人员的预测。", fontsize=9)
fig.savefig(base/"generalization.png", dpi=145, facecolor="white")
