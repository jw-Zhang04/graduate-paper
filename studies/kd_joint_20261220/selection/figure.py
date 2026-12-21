"""Paired comparisons for the two study questions. Run after score_policies.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd

root = Path(__file__).parent/"results"
data = pd.read_csv(root/"contrasts.csv").set_index(["ds","contrast"])
plt.rcParams.update({"font.family":"Microsoft YaHei", "font.size":10, "pdf.fonttype":42})
datasets = [("KU","KU-HAR"),("MOT","MotionSense"),("WISDM","WISDM")]
panels = [
    ("A    只用训练人员选方案", ["teacher-baseline","mix-baseline"], ["含投影选择 − 无教师选择","混合选择 − 无教师选择"]),
    ("B    固定高强度监督", ["PG2-E2","PG2-CE"], ["投影 − 完整蒸馏","投影 − 硬标签"]),
]
ink, muted = "#152E42", "#4C6071"
styles = [("#006F69","o"),("#AD4617","D")]
fig, axes = plt.subplots(1,2,figsize=(12.0,4.2))
fig.subplots_adjust(left=.114,right=.897,top=.752,bottom=.212,wspace=.73)
for ax,(title,keys,labels) in zip(axes,panels):
    ax.set_title(title, loc="left", color=ink, fontsize=13, weight="bold", pad=42)
    handles = [Line2D([],[],color=c,marker=m,lw=1.5,ms=5) for c,m in styles]
    ax.legend(handles, labels, ncol=2, bbox_to_anchor=(-.015,1.165), loc="upper left",
              fontsize=9.2,frameon=False,handlelength=1.4,handletextpad=.55,borderaxespad=0,columnspacing=1.3)
    ax.axvline(0, color="#768391", lw=1.1)
    ax.set_ylim(-.88,4.88)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="x", labelsize=9, length=0, colors=muted, pad=5)
    ax.grid(axis="x",color="#DAE1E6", lw=.7)
    ax.set_axisbelow(True)
    ax.margins(x=.055)
    tr = ax.get_yaxis_transform()
    ax.text(1.045,4.86,"分差    提高人数",transform=tr,color=muted,fontsize=9)
    for y,(ds,label) in zip((4,2,0),datasets):
        if y:
            ax.axhline(y-1,color="#DAE1E6",lw=.7)
        n = int(data.loc[(ds,keys[0]),"users"])
        ax.text(-.065,y+.16,label,transform=tr,ha="right",va="center",color=ink,weight="bold")
        ax.text(-.065,y-.34,f"{n} 人",transform=tr,ha="right",va="center",color=muted,fontsize=9)
        for offset,(color,marker),key in zip((.29,-.29),styles,keys):
            a = data.loc[(ds,key)]
            assert a.low<=a.delta<=a.high and a.up+a.down<=n
            z = y+offset
            ax.plot([a.low,a.high],[z,z],lw=2,color=color,solid_capstyle="round")
            ax.plot(a.delta,z,marker,color=color,ms=6,markeredgewidth=.65,markeredgecolor="white")
            ax.text(1.167,z,f"{a.delta:+.2f}".replace("-","−"),color=color,ha="right",va="center",transform=tr)
            ax.text(1.30,z,f"{int(a.up)}/{n}",color=muted,ha="right",va="center",transform=tr,fontsize=9)
    ax.set_xlabel("新用户宏 F1 差值（点）",color=ink,labelpad=5)
fig.text(.018,.025,"点为配对均值，横线为人员和种子重抽的 95% 区间。正值表示前项更高。KU-HAR 为新增人群，其余为开发库。",color=muted,fontsize=9)
for ext in ("png","pdf"):
    fig.savefig(root/("comparison."+ext),dpi=170,bbox_inches="tight",pad_inches=.13,facecolor="white")
plt.close(fig)

# The two differences refer to the same fitted models within each fold.
obj = pd.read_csv(root/"objective.csv")
reward = obj.groupby(["ds","h","arm"]).between.mean().unstack()
fig, axes = plt.subplots(2,3,figsize=(10.8,5.7),sharey="row",sharex=True)
fig.subplots_adjust(left=.115,right=.99,bottom=.19,top=.77,hspace=.12,wspace=.10)
fig.text(.016,.936,"同一份额外监督，从只给分类头改成只给特征提取层",color=ink,fontsize=14,weight="bold")
for col,(ds,label) in enumerate(datasets):
    upper, lower = axes[:,col]
    upper.set_title(label,fontsize=11,color=ink,pad=8,weight="bold")
    for off,(a,b),legend,(color,_) in zip(
            (-.18,.18), [("E_PG","PG_E"),("U_G","G_U")],
            ["保留逐窗竞争比例变化","同人同动作内固定竞争比例"],styles):
        x = [h+off for h in range(4)]
        r = reward.loc[ds]
        assert list(r.index)==list(range(4))
        upper.bar(x,1000*(r[a]-r[b]),.31,color=color,label=legend)
        lower.bar(x,data.loc[(ds,a+"-"+b),["f0","f1","f2","f3"]],.31,color=color)
    for ax in (upper,lower):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DEE4E8",linewidth=.65)
        ax.axhline(0,color="#708292",lw=.95)
        ax.tick_params(length=0,labelsize=9,colors=muted)
    upper.set_yticks([0,10,20,30])
    lower.set(yticks=[-2,-1,0,1],ylim=(-2.4,1.03),xticks=range(4),xticklabels=[f"折 {h}" for h in range(4)])
axes[0,0].set_ylabel("均值项 B 之差 × 1,000",color=ink,labelpad=13)
axes[1,0].set_ylabel("新用户宏 F1 之差（点）",color=ink,labelpad=13)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.008,.914),
           frameon=False,ncol=2,fontsize=10)
fig.text(.016,.064,"上排正值表示模型更多地靠拟合训练者的平均分配降低损失。下排负值表示同组模型在新用户上的分类变差。",fontsize=9,color=muted)
fig.text(.016,.022,"每对柱为同一留人折的两种干预，各取六个配对种子的均值。折间训练人员重叠。",fontsize=9,color=muted)
for ext in ("png","pdf"):
    fig.savefig(root/("mechanism."+ext),dpi=170,bbox_inches="tight",pad_inches=.13,facecolor="white")
