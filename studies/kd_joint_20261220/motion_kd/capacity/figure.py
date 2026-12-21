"""A common scale for all three macro-F1 panels. Intervals condition on the saved fits."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
import pandas as pd

HERE = Path(__file__).resolve().parent
for font in Path("C:/Windows/Fonts").glob("msyh*.ttc"):
    fontManager.addfont(str(font))
ink,gray,grid = "#132E48","#506679","#DFE6EB"
teal,orange = "#007870","#BD4926"
mpl.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
    "font.size":11,"axes.unicode_minus":False,"text.color":ink,
    "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
    "axes.edgecolor":grid,"xtick.color":gray,"ytick.color":ink})

def table(name):
    return pd.concat(pd.read_csv(root/name) for root in [HERE/"results",HERE/"results/WISDM"])

scores = table("contrasts.csv").query("stop=='common' and term=='E-H50'")
paths = table("route_effects.csv").query("width=='base' and metric=='F1'")
views = ["index","other","external"]
labels = ["MotionSense 原评分","同人其他录制","WISDM 新人群"]
fig,axes = plt.subplots(2,2,figsize=(15.2,9.1))
fig.subplots_adjust(left=.155,right=.945,wspace=.69,hspace=.83,top=.77,bottom=.16)
fig.text(.035,.931,"教师对其他动作的逐窗评分，如何影响新用户识别？",size=22,weight="bold")
fig.text(.035,.871,"固定每窗真实动作的概率  /  软监督权重 50%  /  前两行共用 24 人，第三行另有 48 人  /  每人六种子平均",size=12,color=gray)

def panel(ax,title,frame,axis,keys,names,kl=False):
    ax.set_title(title,loc="left",fontsize=14,weight="bold",pad=37)
    for x,(name,color) in zip((0,.49),zip(names,(teal,orange))):
        ax.text(x,1.095,"●  "+name,transform=ax.transAxes,color=color,weight="bold",fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=grid,lw=.75)
    ax.axvline(0,color="#718796",lw=1.1)
    ax.tick_params(length=0,pad=7)
    lim = (-.024,.005) if kl else (-3.7,2.5)
    ax.set(xlim=lim,ylim=(2.47,-.47),yticks=[0,1,2],yticklabels=labels)
    for i,v in enumerate(views):
        for key,dy,color in zip(keys,(-.17,.17),(teal,orange)):
            r = frame[(frame.view==v)&(frame[axis]==key)].iloc[0]
            y = i+dy
            ax.plot([r.lo,r.hi],[y,y],color=color,lw=1.8)
            ax.plot(r["mean"],y,"o",color=color,ms=6)
            value = format(r["mean"],"+.4f" if kl else "+.2f")
            ax.text(1.015,y,value,transform=ax.get_yaxis_transform(),ha="left",va="center",color=color,fontsize=10,weight="bold")

panel(axes[0,0],"A    与参考教师的 KL 差，越低越接近",scores.query("metric=='KL'"),
      "width",["base","wide"],["原宽","双宽"],True)
panel(axes[0,1],"B    完整蒸馏相对共享比例的宏 F1 差",scores.query("metric=='F1'"),
      "width",["base","wide"],["原宽","双宽"])
panel(axes[1,0],"C    额外细节传给哪一层，原宽宏 F1 效应",paths,
      "term",["encoder","head"],["编码器平均效应","分类头平均效应"])
panel(axes[1,1],"D    仅分类头接收细节时的宏 F1 差",paths,
      "term",["HE-EE","HE-CE"],["相对完整蒸馏","相对硬标签"])
fig.text(.035,.058,"点为按人等权的配对均值，线为固定划分的 95% 人员重抽区间。B 至 D 的单位为 F1 点，向右表示识别改善。",color=gray)
fig.savefig(HERE/"pathways.png",dpi=140,facecolor="white")
