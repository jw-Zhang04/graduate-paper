"""Draw the primary contrast, its weighting, and the local intervention."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import fontManager

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
for font in Path("C:/Windows/Fonts").glob("msyh*.ttc"):
    fontManager.addfont(str(font))
ink, muted, blue, orange, grid = "#17334b", "#506778", "#087b80", "#be512b", "#d8e3e6"
mpl.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                     "axes.unicode_minus":False,"font.size":11,"text.color":ink,
                     "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
                     "axes.edgecolor":grid,"xtick.color":muted,"ytick.color":ink})
fig, axes = plt.subplots(2,2,figsize=(13.6,8.3))
fig.subplots_adjust(left=.117,right=.953,top=.782,bottom=.142,wspace=.42,hspace=.84)
fig.text(.04,.93,"其他四类的教师分数，会改变走路与上楼的判别",size=21,weight="bold")
fig.text(.04,.875,"MotionSense   /   仅恢复下楼、慢跑、站立、坐姿的逐窗监督（B 相对 K）   /   4 折，6 个种子，其他录制",color=muted)

def setup(ax,title,sub):
    ax.text(0,1.21,title,transform=ax.transAxes,weight="bold",size=14)
    ax.text(0,1.06,sub,transform=ax.transAxes,color=muted,size=10)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="x",color=grid,linewidth=.7)
    ax.set_axisbelow(True)
    ax.axvline(0,color=muted,lw=.9)

a,b,c,d = axes.ravel()
setup(a,"01   差距拉开，主要来自参照窗","上楼减走路的分差变化，横线为按人重抽的 95% 区间")
s = pd.read_csv(OUT/"summary.csv").query("view=='other' and pair=='B-K'").set_index("metric")
for j,key in enumerate(["relative","conflict","anchor"]):
    v=s.loc[key]
    a.plot([v.lo,v.hi],[j,j],lw=2.4,color=blue)
    a.plot(v["mean"],j,"o",color=blue,ms=8)
    a.text(.083,j,f"{v['mean']:+.4f}",va="center",weight="bold",size=10)
a.set(yticks=range(3),yticklabels=["相对变化","冲突窗","参照窗"],ylim=(2.5,-.5),xlim=(-.06,.113),xticks=[-.05,0,.05])
setup(b,"02   17 人同向，窗口数差异很大","每点一人，横轴为相对变化，纵轴为配对冲突窗数（对数刻度）")
p = pd.read_csv(OUT/"people.csv").query("pair=='B-K' and view=='other'")
b.set_yscale("log")
b.scatter(p.relative,p.n_bad,c=np.where(p.relative>0,blue,orange),s=45,edgecolors="white",linewidth=.6)
for person in (23,21):
    pt=p.loc[p.person==person].iloc[0]
    b.annotate(f"{person} 号 · {pt.n_bad} 窗",(pt.relative,pt.n_bad),xytext=(7,3),textcoords="offset points",size=9)
b.set(xlim=(-.088,.24),ylim=(.7,210),yticks=[1,5,20,100],yticklabels=["1","5","20","100"])
b.tick_params(which="minor",length=0)
b.text(.62,.84,f"按人 {p.relative.mean():+.4f}\n按窗 {np.average(p.relative,weights=p.n_bad):+.4f}",transform=b.transAxes,va="top",size=10)
setup(c,"03   下楼样本中的两类比例起作用","同一 AdamW 状态下临时更新一次，相对分差变化 × 10⁴")
local = pd.read_csv(OUT/"local_steps.csv.gz").groupby(["probe","person"]).relative.mean().groupby("probe").mean()*1e4
vals=local[["B","down","pinned","rest"]].to_numpy()
setup(d,"04   走路误报在不同类别间转移","2,767 个真实走路窗，六种子合计，预测次数净增减")
t = pd.read_csv(OUT/"transitions.csv").query("view=='other' and pair=='B-K' and truth=='wlk'")
shift=t.groupby("after")["count"].sum().sub(t.groupby("before")["count"].sum(),fill_value=0)
assert shift.sum()==0
for ax,numbers,labels,lim,fmt in [(c,vals,["其他四类","仅下楼","下楼固定比例","另三类"],(-1.8,6.7),"+.2f"),
        (d,shift.reindex(["ups","wlk","dws","jog","std","sit"],fill_value=0).to_numpy(),
         ["上楼","走路（正确）","下楼","慢跑","站立","坐姿"],(-162,130),"+.0f")]:
    ax.barh(range(len(labels)),numbers,color=np.where(numbers>0,blue,orange),height=.57)
    ax.set(yticks=range(len(labels)),yticklabels=labels,ylim=(len(labels)-.5,-.5),xlim=lim)
    for i,value in enumerate(numbers):
        ax.annotate(format(value,fmt) if value else "0",(value,i),xytext=(5 if value>=0 else -5,0),
                    textcoords="offset points",va="center",ha="left" if value>=0 else "right",size=10)
fig.text(.04,.052,"冲突窗为教师共同误判成上楼的走路窗，参照窗为同段教师都认对的走路窗。固定比例保留两类概率总和。单步效应不能换算成最终错误占比。",color=muted,size=10)
fig.savefig(HERE/"boundary.png",dpi=155)
