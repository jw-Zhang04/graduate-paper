"""Paired score margins in the randomized follow-up, with the unexposed comparison."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

root = Path(__file__).resolve().parent
table = pd.read_csv(root/"results/assignment_summary.csv").set_index(["dataset","teacher","role"])
order = [(d,t) for d in ("USC","MOT") for t in ("tree","deep")]
seen = table.xs("seen",level="role").loc[order]
control = table.xs("unseen",level="role").loc[order]
ink,gray,red,blue,teal = "#112f45","#52697a","#b3482d","#185d98","#087761"
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"pdf.fonttype":42})
fig = plt.figure(figsize=(12,5.55),dpi=150)
def label(x,y,txt,size=11,color=ink,bold=False):
    fig.text(x,y,txt,fontsize=size,weight="bold" if bold else "normal",color=color,va="center")
label(.033,.928,"按人细化后，学生给正确动作与竞争动作的分数差如何变化？",17,ink,True)
label(.033,.845,"随机分配训练目标，在同一窗上比较按人细化与组内共享。再按教师给竞争动作加分或减分，把窗口分成两组。",10.5,gray)
label(.177,.733,"A    正确动作相对竞争动作的分数差变化",11.5,ink,True)
label(.591,.733,"B    加分组减去减分组的差值",11.5,ink,True)
ax1 = fig.add_axes([.177,.25,.345,.37])
ax2 = fig.add_axes([.591,.25,.367,.37])
for ax in (ax1,ax2):
    ax.set(ylim=(3.5,-.5),yticks=[])
    ax.axhspan(-.5,1.5,color="#eef4f7",lw=0)
    ax.axhspan(1.5,3.5,color="#f7f9fb",lw=0)
    ax.axvline(0,color="#91a5b6",lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x",colors=gray,labelsize=9,length=0,pad=5)
for i,(d,t) in enumerate(order):
    y=.25+.37*(3.5-i)/4
    label(.033,y+.015,"USC-HAD" if d=="USC" else "MotionSense",10.4,ink,True)
    label(.033,y-.018,"树教师" if t=="tree" else "深度教师",9,gray)
    for j,(col,c) in enumerate([("margin_up",red),("margin_down",blue)]):
        v = seen.loc[(d,t),col]
        y0 = i-.15+.30*j
        ax1.plot([0,v],[y0,y0],color=c,lw=2.2)
        ax1.plot(v,y0,"o",color=c,ms=6)
        ax1.annotate(f"{v:+.3f}",(v,y0),xytext=(7 if v>=0 else -7,0),
                     textcoords="offset points",va="center",ha="left" if v>=0 else "right",fontsize=9.4,color=c)
    for j,(data,c) in enumerate([(seen,teal),(control,gray)]):
        r = data.loc[(d,t)]
        y0 = i-.15+.30*j
        ax2.plot([r.margin_gap_lo,r.margin_gap_hi],[y0,y0],color=c,lw=1.8)
        ax2.plot(r.margin_gap,y0,"o" if not j else "s",color=c,ms=6)
lim = 1.6*seen[["margin_up","margin_down"]].abs().max().max()
ax1.set_xlim(-lim,lim)
ax2.margins(x=.07)
for ax,items in [(ax1,[(red,"竞争动作获加分"),(blue,"竞争动作被减分")]),
                 (ax2,[(teal,"训练见过该人"),(gray,"未见该人，负对照")])]:
    handles=[Line2D([],[],color=c,lw=0,marker="s" if c==gray else "o",label=name) for c,name in items]
    ax.legend(handles=handles,loc="lower left",bbox_to_anchor=(0,1.002),ncol=2,frameon=False,
              fontsize=9.6,handlelength=1.0,borderaxespad=0,columnspacing=1.3,labelcolor=gray)
label(.033,.12,"横轴为模型原始分数差（logit）的变化。左图只看训练见过的人，负值表示正确动作相对指定竞争动作的优势减小。",9.7,gray)
label(.033,.066,"右图线段为按人和配对种子重抽的 95% 描述区间。两库共 38 人，六个学生种子。两类教师共用同一随机分配表。",9.7,gray)
fig.savefig(root/"competition.png")
fig.savefig(root/"competition.pdf")
