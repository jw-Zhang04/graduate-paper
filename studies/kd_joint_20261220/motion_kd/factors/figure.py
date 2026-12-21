"""Plot paired effects, not rankings of the many exploratory configurations."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.font_manager import fontManager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for font in Path("C:/Windows/Fonts").glob("msyh*.ttc"):
    fontManager.addfont(str(font))
ink, grey, grid = "#132e48", "#526778", "#dce4e9"
colors = ["#107875","#bd5126"]
mpl.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                     "font.size":11,"axes.unicode_minus":False,"text.color":ink,
                     "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
                     "axes.edgecolor":grid,"xtick.color":grey,"ytick.color":ink})
df = pd.read_csv(HERE/"results/contrasts.csv").query("metric=='F1'").set_index(["view","contrast"])
levels = pd.read_csv(HERE/"results/levels.csv").set_index(["view","arm"])
fig,axes = plt.subplots(2,2,figsize=(14.8,9.1))
fig.subplots_adjust(left=.144,right=.958,wspace=.53,hspace=.78,top=.80,bottom=.143)
fig.text(.042,.933,"什么条件下，完整蒸馏能改善跨人识别？",size=22,weight="bold")
fig.text(.043,.881,"MotionSense   /   24 人，四折，六种子   /   两批录制来自同一组人   /   单位为宏 F1 点",color=grey)
for j,txt in enumerate(["原评分窗","其他录制"]):
    fig.text(.735+.107*j,.91,"●  "+txt,color=colors[j],size=12,weight="bold")


def setup(ax,title,desc):
    ax.text(0,1.21,title,transform=ax.transAxes,fontsize=14,weight="bold")
    ax.text(0,1.065,desc,transform=ax.transAxes,fontsize=10,color=grey)
    ax.tick_params(length=0,pad=6)


def forest(ax,labels,keys,limits):
    ax.axvline(0,color=grey,lw=1)
    ax.grid(axis="x",color=grid,linewidth=.7)
    ax.set_axisbelow(True)
    for j,v in enumerate(["index","other"]):
        for i,k in enumerate(keys):
            val = df.loc[(v,k)]
            y = i-.145+.29*j
            ax.plot([val.lo,val.hi],[y,y],color=colors[j],lw=1.65)
            ax.plot(val["mean"],y,"o",ms=6,color=colors[j])
            ax.text(1.015,y,f"{val['mean']:+.2f}",color=colors[j],ha="left",va="center",
                    transform=ax.get_yaxis_transform(),size=9,weight="bold")
    ax.set(xlim=limits,ylim=(len(keys)-.55,-.45),yticks=range(len(keys)),yticklabels=labels)


a,b,c,d=axes.ravel()
setup(a,"01   保留非真类细节的代价随权重而变","六轴原窗，完整蒸馏 E 减去共享比例 H")
forest(a,["T=1，权重 25%","T=1，权重 50%","T=2，权重 25%","T=2，权重 50%"],
       [f"T{t}_{w}_E-H" for t in (1,2) for w in (25,50)],(-2.55,1.42))
setup(b,"02   多次评分取均值也能改善旧结果","六轴完整蒸馏，T=2，权重 50%。正值表示前者更好")
forest(b,["同步 − 原窗","同步 − 同窗错配","均值 − 原窗","均值 − 同步"],
       ["6_E_same-raw","6_E_same-shift","mean-raw","mean-same"],(-.94,2.55))
setup(c,"03   两个最值得跟进的交互","差中差，衡量一个因素改变另一个因素的效果")
forest(c,["权重 × 非真类细节","六轴 × 非真类细节","权重 × 同步评分","温度 × 权重"],
       ["l_E-H.bxc","v_raw.axc","j_raw.bxc","TxWeight_E"],(-1.62,1.78))
setup(d,"04   原配方改善后，与简单基线仍有差距","完整蒸馏的四种组合均用六轴、T=2")
d.grid(axis="x",color=grid,linewidth=.7)
d.set_axisbelow(True)
for j,v in enumerate(["index","other"]):
    for i,arm in enumerate(["6_raw_E","6_same_E","T2_25_E","J2_25_same","CE","LS"]):
        y=i-.15+.30*j
        val=levels.at[(v,arm),"F1"]
        d.plot(val,y,"o",ms=6,color=colors[j])
        d.text(val+.085,y,f"{val:.2f}",va="center",color=colors[j],size=9,weight="bold")
d.axhline(3.5,color=grid,lw=1)
d.set(xlim=(85.55,89.91),ylim=(5.5,-.55),yticks=range(6),
      yticklabels=["原窗 50%","同步 50%","原窗 25%","同步 25%","硬标签","标签平滑"])
fig.text(.042,.048,"横线是固定模型和划分下按人配对重抽的 95% 描述区间，未校正多重比较。交互方向见报告，不能把不同组合的增益直接相加。",color=grey,size=10)
fig.savefig(HERE/"effects.png",dpi=136)
