"""Offline figure drawn directly from the paired trajectory tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

root = Path(__file__).parent/"results"
diff = pd.read_csv(root/"differences.csv")
actions = pd.read_csv(root/"actions.csv").set_index(["arm","step","action"])
stats = pd.read_csv(root/"contrasts.csv").set_index("metric")
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10})
ink,muted,grid = "#132f43","#4b6571","#dbe5e8"
red,blue,gold = "#bd451d","#006860","#7757a2"
fig,axes = plt.subplots(2,2,figsize=(12,7.35))
fig.subplots_adjust(left=.076,right=.955,top=.794,bottom=.13,wspace=.31,hspace=.65)
fig.text(.032,.95,"WISDM   /   只改变特征层收到的人员混淆方向",color=ink,fontsize=17,weight="bold")
fig.text(.033,.902,"手机五类活动    ·    48 名留出用户    ·    四折，六个配对种子    ·    共享组 G2 为中点",color=muted,fontsize=10.5)


def style(ax,title):
    ax.set_title(title,loc="left",color=ink,weight="bold",fontsize=12,pad=11)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,labelsize=9,colors=muted,pad=5)
    ax.grid(axis="y",color=grid,lw=.75)
    ax.axhline(0,color="#899ba6",lw=1)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xticks(np.arange(0,601,100))
    ax.set_xlim(0,610)
    ax.set_xlabel("训练步数",color=muted,labelpad=5)


def line(ax,x,y,color,marker,label):
    ax.plot(x,y,lw=1.9,marker=marker,ms=4.6,markeredgecolor="white",
            markeredgewidth=.45,color=color,label=label,clip_on=False)


for ax,title,side,field,factor in [
    (axes[0,0],"A   训练窗沿教师方向的响应差  × 1,000","train","response",1000),
    (axes[0,1],"B   留出用户宏 F1 差（点）","test","F1",1)]:
    style(ax,title)
    for name,color,marker,label in [("Plus_G-G2",red,"o","正向 − 共享"),("Minus_G-G2",blue,"s","反向 − 共享")]:
        g = diff[(diff.side==side)&(diff.pair==name)]
        assert g.step.iloc[-1]==600
        line(ax,g.step,factor*g[field],color,marker,label)
    ax.margins(y=.15)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,frameon=False,
           loc="upper right",bbox_to_anchor=(.96,.94),labelcolor=ink)

ax = axes[1,0]
style(ax,"C   报为慢跑的比例差，正向减反向（百分点）")
for c,color,marker,label in [("walk",red,"o","真实走路"),("stairs",gold,"^","真实楼梯"),("jog",blue,"s","真实慢跑")]:
    gap = actions.loc["Plus_G"].xs(c,level="action").to_jog-actions.loc["Minus_G"].xs(c,level="action").to_jog
    line(ax,gap.index,gap.values,color,marker,label)
ax.legend(ncol=3,loc="upper left",frameon=False,labelcolor=ink,fontsize=9,handlelength=1.4,columnspacing=1.3)
ax.margins(y=.29)

ax = axes[1,1]
ax.set_title("D   第 600 步留出用户宏 F1 差（点）",loc="left",color=ink,weight="bold",fontsize=12,pad=11)
ax.spines[:].set_visible(False)
ax.tick_params(colors=muted,labelsize=9,length=0,pad=5)
ax.axvline(0,color="#899ba6",lw=1)
ax.grid(axis="x",color=grid,lw=.7)
ax.set_axisbelow(True)
ax.set_yticks([2,1,0],["正向 − 反向","正向 − 共享","反向 − 共享"])
ax.set_ylim(-.6,2.55)
for y,pair,color in [(2,"Plus_G-Minus_G",ink),(1,"Plus_G-G2",red),(0,"Minus_G-G2",blue)]:
    row = stats.loc["F1_"+pair]
    assert row.low<row["mean"]<row.high
    ax.plot([row.low,row.high],[y,y],color=color,lw=2,solid_capstyle="round")
    ax.plot(row["mean"],y,"o",color=color,ms=7,markeredgecolor="white")
    ax.text(row["mean"],y+.20,f'{row["mean"]:+.2f}'.replace("-","−"),color=color,ha="center",weight="bold")
ax.xaxis.set_major_locator(MaxNLocator(5))
ax.set_xlabel("横线为 95% 描述区间",color=muted,labelpad=5)
fig.text(.033,.025,"A 的正值表示更顺着教师的人员混淆方向。C 按每人每个真实动作的窗口数计。D 仅重抽人员与配对种子，未重做分折或训练。",fontsize=9,color=muted)
fig.savefig(root/"direction.png",dpi=165,facecolor="white")
plt.close(fig)

train = pd.read_csv(root/"timing_train.csv")
held = pd.read_csv(root/"timing_test.csv").set_index(["pair","metric"])
fig,(a,b) = plt.subplots(1,2,figsize=(12,4.95))
fig.subplots_adjust(left=.067,right=.958,top=.71,bottom=.214,wspace=.41)
fig.text(.032,.921,"WISDM   /   在第 300 步之后切换特征层监督",color=ink,fontsize=16,weight="bold")
fig.text(.033,.85,"同一起点复制模型、BN 与 AdamW 状态    ·    每条轨迹均在第 600 步结束",color=muted)
style(a,"A   训练窗交叉熵差，正向减共享  × 1,000")
a.set_xticks([301,350,450,600])
a.set_xlim(296,610)
a.margins(y=.15)
for key,color,marker,label,offset in [
    ("early",blue,"s","仅前半程",.21),("late",red,"o","仅后半程",0),("both",gold,"^","全程",-.21)]:
    v = train[train.pair=="P_"+key]
    assert v.step.tolist()==[301,350,450,600]
    line(a,v.step,v.CE*1000,color,marker,label)
    for ypos,metric in enumerate(["jog_recall","stairs_jog","walk_jog"]):
        v = held.loc["P-M_"+key,metric]
        y = ypos+offset
        b.plot([v.low,v.high],[y,y],color=color,lw=1.6,solid_capstyle="round")
        b.plot(v["mean"],y,marker,color=color,ms=6,markeredgecolor="white",markeredgewidth=.5)
b.set_title("B   报慢跑的比例差，正向减反向（百分点）",loc="left",color=ink,weight="bold",fontsize=12,pad=11)
b.set_yticks([0,1,2],["慢跑召回","楼梯误报","走路误报"])
b.set_ylim(-.46,2.46)
b.spines[:].set_visible(False)
b.set_axisbelow(True)
b.grid(axis="x",color=grid,lw=.75)
b.axvline(0,color="#899ba6",lw=1,zorder=1)
b.tick_params(colors=muted,labelsize=9,length=0,pad=5)
b.set_xlabel("第 600 步，横线为 95% 描述区间",color=muted,labelpad=5)
fig.legend(*a.get_legend_handles_labels(),frameon=False,ncol=3,loc="upper right",bbox_to_anchor=(.968,.91),
           labelcolor=ink,fontsize=9,columnspacing=1.2,handlelength=1.8)
fig.text(.033,.041,"图例表示在哪个时段加入人员差异，其余时段都用共享监督。A 按 24 组配对训练取均值。B 在 48 名留出人上计算。",fontsize=9,color=muted)
fig.savefig(root/"timing.png",dpi=165,facecolor="white")
