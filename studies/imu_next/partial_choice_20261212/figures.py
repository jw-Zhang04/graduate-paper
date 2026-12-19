"""Standalone research figures generated entirely from the saved estimates."""
import argparse
import os
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from design import HERE, LEVELS, PANELS

_config = TemporaryDirectory()
os.environ["MPLCONFIGDIR"] = _config.name
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 11,
                     "axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.spines.bottom": False, "svg.fonttype": "path"})
INK = "#162D42"
SLATE = "#455D70"
GRAY = "#9AABB5"
GRID = "#DBE4E8"
SEA = "#00786B"
COPPER = "#B84922"
VIOLET = "#6357A2"
METHOD = {"native": "原尺度", "common_g": "统一 g", "rms": "RMS"}
COLOR = {"native": COPPER, "common_g": SEA, "rms": VIOLET}
MODEL = "trees128"


def canvas(title, sub, size=(14, 9)):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(.045, .954, title, fontsize=21, color=INK, va="top", fontweight="bold")
    fig.text(.046, .895, sub, fontsize=11, color=SLATE, va="top")
    return fig


def axes(fig, box, name):
    ax = fig.add_axes(box)
    ax.set_title(name, color=INK, fontsize=13, fontweight="bold", loc="left", pad=14)
    ax.tick_params(length=0, colors=SLATE, pad=7)
    return ax


def note(fig, x, y, s):
    fig.text(x, y, s, color=SLATE, va="center", fontsize=10)


def emit(fig, name):
    target = HERE / "figures"
    target.mkdir(exist_ok=True)
    fig.savefig(target / (name+".png"), dpi=150, facecolor="white")
    fig.savefig(target / (name+".svg"), facecolor="white")
    plt.close(fig)


def signed(x):
    return f"{x:+.2f}" if abs(x) >= .005 else "0.00"


def gap_plot(ax):
    tab = pd.read_csv(HERE/"endpoints.csv")
    tab = tab[(tab.end=="both") & (tab.A_direction == -1) & (tab["mode"] == MODEL)].set_index("view")
    gp = tab.native-tab.common_g
    ax.set_xlim(-2.8, 3.8)
    ax.set_ylim(-.7, 4.72)
    ax.set_xticks(np.arange(-2, 4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: str(int(x)) if x <= 0 else "+"+str(int(x))))
    ax.grid(axis="x", color=GRID, lw=.75)
    ax.axvline(0, color=SLATE, lw=.9)
    ax.set_yticks([4-i for i in range(5)], [f"{h} 帧" for h in LEVELS])
    ax.set_axisbelow(True)
    for i, h in enumerate(LEVELS):
        y = 4-i
        a, b = gp["A"+str(h)], gp["B"+str(h)]
        ax.plot([a,b], [y,y], color=GRAY, lw=1.4)
        for v, sym, color, label in ((a,"o",COPPER,"同段 A"), (b,"s",SEA,"另段位置对照 B")):
            ax.scatter(v,y, s=71, marker=sym, color=color, label=label if i==0 else None, zorder=3)
            right = (v == max(a,b))
            ax.annotate(signed(v), (v,y), xytext=(10 if right else -10,0), textcoords="offset points",
                        va="center", ha="left" if right else "right", color=color, fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.125), ncol=2, frameon=False, fontsize=10)


def decision_grid(ax):
    lock = pd.read_csv(HERE/"choices.csv").set_index(["panel","policy"])
    ax.set_xlim(-1.65, 6)
    ax.set_ylim(-.65, 4.5)
    ax.axis("off")
    for i, f in enumerate(PANELS):
        ax.text(i+.5, 4.18, "已知人" if f==-1 else "留折 "+str(f), ha="center", va="center", color=SLATE, fontsize=10)
    for j, (v,label) in enumerate(zip(("A0","A83","B0","D"),("A · 0 帧","A · 83 帧","B · 自然","D · 留人"))):
        y = 3-j
        ax.text(-.08, y+.5, label, ha="right", va="center", color=INK)
        for i, f in enumerate(PANELS):
            row = lock.loc[(f,"trees128/all/"+v), :]
            color = COLOR[row.method]
            ax.add_patch(plt.Rectangle((i+.025,y+.03),.95,.94, color=color, linewidth=0, alpha=.095))
            ax.text(i+.5,y+.665,METHOD[row.method],ha="center",va="center",color=color,fontsize=10.5,fontweight="bold")
            ax.text(i+.5,y+.285,f"{int(row.single_seed_agree)}/40",ha="center",va="center",color=SLATE,fontsize=9)
    ax.text(-1.6,-.44,"下行数字为单个种子作出相同选择的次数。",fontsize=10,color=SLATE)


def external_scores(ax):
    tab = pd.read_csv(HERE/"outer_scores.csv").set_index(["regime","policy"])
    ax.set_xlim(-.2,4.4)
    ax.set_ylim(-.7,5.9)
    ax.axis("off")
    for x, t in [(0,"选法"), (2.45,"已知人"), (3.88,"留人五折")]:
        ax.text(x,5.46,t,ha="left" if x==0 else "right",va="center",color=SLATE)
    for i, (name,p) in enumerate((("同段 0 帧","all/A0"),("同段 83 帧","all/A83"),("另段验证","all/B0"),
                                    ("按人验证","all/D"),("固定统一 g","fixed/common_g"),("固定 RMS","fixed/rms"))):
        y=4.65-i*.855
        ax.hlines(y+.4,-.02,4.05,colors=GRID,lw=.8)
        ax.text(0,y,name,ha="left",va="center",color=INK)
        for x,r in ((2.45,"known"),(3.88,"unseen")):
            val=tab.loc[(r,"trees128/"+p),"f1"]
            ax.text(x,y,f"{val:.2f}",ha="right",va="center",color=INK,fontweight="bold" if i<2 else "normal")


def effects(ax):
    items = []
    for folder, regime, line in ((HERE, "known","已知人"), (HERE, "unseen","官方留人"),
                                 (HERE/"balanced","unseen","平衡留人")):
        t = pd.read_csv(folder/"outer_contrasts.csv")
        x = t[(t.regime == regime) & (t.a == "trees128/all/A0") & (t.b == "trees128/all/A83")].iloc[0]
        items.append((line, x.difference, x.reselect_p025, x.reselect_p975))
    allv = np.array([r[1:] for r in items])
    low, high = min(0,allv.min()), max(0,allv.max())
    margin = max((high-low)*.13, .35)
    ax.set_xlim(low-margin,high+margin)
    ax.set_ylim(-.6,2.8)
    ax.set_yticks([2,1,0],[r[0] for r in items])
    ax.axvline(0, color=GRAY, lw=1)
    ax.grid(axis="x",color=GRID,lw=.75)
    ax.set_axisbelow(True)
    for i, (_,v,l,h) in enumerate(items):
        y=2-i
        ax.hlines(y,l,h,color=SEA,lw=2.3)
        ax.vlines([l,h],y-.065,y+.065,color=SEA,lw=1.4)
        ax.scatter(v,y,color=INK,s=49,zorder=3)
        ax.text((low+high)/2,y+.26,f"{signed(v)}   [{signed(l)}, {signed(h)}]",
                ha="center",va="center",color=INK,fontsize=10)


def overview():
    fig = canvas("同一批动作，验证时的声音会改变哪项选择？",
                 "ExtraSensory     50 人   /   15 类   /   582 段开发   /   512 段整段留出     ·     128 树，40 个选型种子，另 40 个终训种子")
    gap_plot(axes(fig,[.097,.586,.36,.218],"A    原尺度减统一 g 的宏 F1 分差（点）"))
    decision_grid(axes(fig,[.532,.53,.43,.275],"B    每种验证条件选择的加速度处理"))
    external_scores(axes(fig,[.075,.131,.39,.28],"C    自然配对的 1,536 个留出窗（宏 F1）"))
    effects(axes(fig,[.603,.158,.327,.252],"D    零帧选法减 83 帧选法（宏 F1 点）"))
    note(fig,.046,.075,"A 轴标的是相对本段中窗的共用帧数。B 组的中窗未进训练，实际与训练共享 0 帧。已知人全局选一次，留人各折单独选。")
    note(fig,.046,.042,"D 的正值表示按 83 帧选型有损失。横线为按人配对重抽并重新选型 2,000 次的 95% 分位范围，模型固定。平衡分折复用同一批人。")
    emit(fig,"selection")


def diagnostics():
    fig=canvas("高验证分依赖哪些训练录制？",
               "只看开发录制    /    同一 128 树配置    /    0 与 83 表示相对本段中窗的位置    /    B 整段均未进训练",
               size=(14,6.8))
    normal=pd.read_csv(HERE/"endpoints.csv")
    normal=normal[(normal.end=="both")&(normal["mode"]==MODEL)&(normal.A_direction==-1)].set_index("view")
    random=pd.read_csv(HERE/"permutation_scores.csv")
    random=random[(random["mode"]==MODEL)&(random.method=="native")].set_index("view")
    views=("A0","A83","B0","B83")
    ax=axes(fig,[.096,.255,.364,.495],"A    打乱整段录制标签后还能认对多少？")
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=GRID,lw=.7)
    ax.set_xlim(0,112)
    ax.set_xticks([0,25,50,75,100])
    ax.set_yticks([3,2,1,0],["同段 0","同段 83","另段 0","另段 83"])
    ax.set_ylim(-.65,3.65)
    for label,delta,arr,c in (("真实标签",.16,normal.native,INK),("置换标签",-.16,random.f1,COPPER)):
        y=np.arange(3,-1,-1)+delta
        x=arr.loc[list(views)].to_numpy()
        ax.barh(y,x,height=.255,color=c,label=label)
        for yy,xx in zip(y,x):
            ax.text(xx+1.3,yy,f"{xx:.1f}",color=c,va="center",fontsize=10)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.10),ncol=2,frameon=False,fontsize=10)
    ax=axes(fig,[.59,.255,.363,.495],"B    投给真类的概率来自哪里？")
    tab=pd.read_csv(HERE/"diagnostics/vote_means.csv").set_index(["method","view"])
    y=np.array([7,6.25,5,4.25,3,2.25,1,.25])
    idx=[(m,v) for v in views for m in ("native","common_g")]
    tab=tab.loc[idx]
    left=np.zeros(len(y))
    for col,label,c in [("center","训练中窗",COPPER),("background","同人第三段",SEA),("other_people","其他人",INK)]:
        x=tab[col].to_numpy()
        ax.barh(y,x,left=left,height=.54,color=c,label=label)
        left+=x
    for yy,xx in zip(y,left):
        ax.text(xx+1,yy,f"{xx:.1f}",color=INK,va="center",fontsize=10)
    ax.set_xlim(0,left.max()*1.15)
    ax.set_yticks(y,[f"{v}   "+METHOD[m] for m,v in idx])
    ax.set_ylim(-.44,7.7)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=GRID,lw=.7)
    ax.legend(loc="upper center",bbox_to_anchor=(.47,-.10),ncol=3,frameon=False,fontsize=10)
    note(fig,.046,.088,"A 采用原尺度，单位为宏 F1。整段录制的三个动作窗共用同一随机标签。置换只用于识别记忆，不能估算真实任务里有多少分来自记忆。")
    note(fig,.046,.046,"B 为真实标签下按类别等权的真类概率（%）。训练中窗在 A 条件下来自同一录制，在 B 条件下来自另一录制。分量相加还原概率，不能直接相加还原 F1。")
    emit(fig,"diagnostics")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",nargs="?")
    parser.add_argument("--only",choices=("overview","diagnostics"))
    args=parser.parse_args()
    if args.only != "diagnostics":
        overview()
    if args.only != "overview":
        diagnostics()
    _config.cleanup()
