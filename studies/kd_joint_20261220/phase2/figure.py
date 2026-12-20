"""Plot unseen E-H changes and matched training/validation losses from saved tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parent
ink, muted, teal, blue, orange = "#172c40","#526879","#00776d","#375c9c","#b74c18"
font = next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei")
             if f in font_manager.get_font_names()), "sans-serif")
plt.rcParams.update({"font.family":font,"axes.unicode_minus":False,"text.color":ink,
                     "axes.titlecolor":ink,"xtick.color":muted,"ytick.color":ink,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":"#ccd8df","font.size":11})
fig, axes = plt.subplots(2,2,figsize=(12,8.8))
fig.subplots_adjust(left=.195,right=.966,bottom=.113,top=.805,wspace=.2,hspace=.88)
fig.text(.04,.937,"完整传递其他动作的概率，学生能得到什么？",size=19,weight="bold")
fig.text(.04,.888,"两种学生收到相同的真类概率。下图比较完整概率 E 和共享其余比例 H，横线为按人配对重抽的 95% 区间。",color=muted)
datasets = {"USC":"USC-HAD","MOT":"MotionSense"}
effects = {ds:pd.read_csv(ROOT/"results"/ds/"effects.csv").query(
    "contrast=='E-H' and endpoint=='common'").set_index("teacher") for ds in datasets}
labels = []
for i,(tag,ds) in enumerate((t,d) for t in ("tree","deep") for d in datasets):
    labels.append(datasets[ds]+("   树教师" if tag=="tree" else "   深度教师"))
    row = effects[ds].loc[tag]
    for ax,k,fmt in zip(axes[0],["cos","f1"],["+.4f","+.2f"]):
        color = teal if tag=="tree" else blue
        ax.hlines(i,row[k+"_low"],row[k+"_high"],color=color,lw=2.4)
        ax.scatter(row[k],i,s=60,color=color,zorder=3)
        ax.text(row[k],i-.17,format(row[k],fmt),color=color,ha="center",va="bottom",size=10,
                bbox=dict(facecolor="white",edgecolor="none",pad=.4))
for ax,title in zip(axes[0],["类内余弦变化   ·   右侧更像教师","宏 F1 变化   ·   右侧分类更准"]):
    ax.set_title(title,loc="left",size=13,pad=10)
    ax.set(ylim=(3.5,-.75))
    ax.set_yticks(range(4),labels if ax==axes[0,0] else [])
fig.text(.04,.475,"第 20 轮继续训练到第 30 轮，留人验证损失如何变化？",size=16,weight="bold")
fig.text(.04,.427,"灰点为训练 NLL，彩点为验证 NLL。左侧表示损失下降。橙色表示训练损失下降、验证损失回升。",color=muted)
models = [("none","CE"),("deep","teacher_2"),("tree","H"),("tree","E"),("deep","H"),("deep","E")]
labels = ["硬标签学生","深度教师","树教师下的 H","树教师下的 E","深度教师下的 H","深度教师下的 E"]
for ax,(ds,title) in zip(axes[1],datasets.items()):
    table = pd.read_csv(ROOT/"results"/ds/"late.csv").groupby(["teacher","arm"])[["train_nll","val_nll"]].mean()
    for i,model in enumerate(models):
        tr,v = table.loc[model]
        color = orange if v>0 and tr<0 else teal
        ax.hlines(i,tr,v,color="#c8d3da",lw=2)
        ax.scatter(tr,i,color="#8697a2",s=30,zorder=3)
        ax.scatter(v,i,color=color,s=53,zorder=3)
        ax.text(.094,i,f"{v:+.3f}",color=color,ha="right",va="center",size=10,
                bbox=dict(facecolor="white",edgecolor="none",pad=.4))
    ax.set(xlim=(-.145,.098),ylim=(5.55,-.55))
    ax.set_title(title,loc="left",size=13,pad=10)
    ax.set_yticks(range(len(models)),labels if ax==axes[1,0] else [])
for ax in axes.flat:
    ax.axvline(0,color="#8197a7",lw=1,zorder=0)
    ax.tick_params(axis="y",length=0,pad=12)
    ax.grid(axis="y",color="#eef2f4")
    ax.set_axisbelow(True)
fig.text(.04,.027,"上图按未见用户等权，六种子先在人内平均。下图只用内层验证。深度教师一行对应给外层学生打分时的选轮模型。",size=10,color=muted)
fig.savefig(ROOT/"mechanism.png",dpi=140,facecolor="white")
