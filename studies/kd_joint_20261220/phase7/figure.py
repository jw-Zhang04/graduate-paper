"""The frozen loss calculation and the retrained held-person result use different units."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent
data = root/"results"
keys = ["dataset","teacher"]
cost = pd.read_csv(data/"objective_means.csv").query("student=='E'").set_index(keys)
levels = pd.read_csv(data/"levels.csv",dtype={"endpoint":str}).query("endpoint=='30'")
f1 = levels.pivot(index=keys,columns="arm",values="F1")
order = [(ds,t) for ds in ("USC","MOT","REALDISP","PAMAP2")
         for t in ("tree","deep") if ds!="PAMAP2" or t=="tree"]
methods = ["USC-HAD","MotionSense","REALDISP","PAMAP2"]
ink,gray,old,new = "#132e43","#486175","#a7482a","#006f70"
plt.rcParams.update({"font.family":"Microsoft YaHei","pdf.fonttype":42,"axes.unicode_minus":False})
fig = plt.figure(figsize=(12,7.1),dpi=145)

def label(x,y,s,size=10.8,color=ink,strong=False):
    fig.text(x,y,s,fontsize=size,color=color,weight="bold" if strong else "normal",va="center")

label(.035,.943,"消去固定人员差异的奖励，学生的分类表现改善了吗？",17.5,ink,True)
label(.035,.875,"左图固定两个已训练的学生，拆开原始损失。右图实际换用新软标签重训，评价未见过的受试者。",11,gray)
panels = [(.186,"完整蒸馏学生在训练目标上的优势","原始损失","扣掉固定项",
           cost.loc[order,["E_gain","without_between"]].to_numpy(),3),
          (.605,"未见用户的宏 F1 相对共享方案的差值（点）","完整蒸馏","投影后重训",
           f1.loc[order,["E","P"]].sub(f1.loc[order,"H"],axis=0).to_numpy(),2)]
for left,title,c1,c2,values,digits in panels:
    label(left,.78,title,11.3,ink,True)
    label(left,.726,"●   "+c1,10,old,True)
    label(left+.134,.726,"◆   "+c2,10,new,True)
    ax = fig.add_axes([left,.211,.351,.465])
    lo,hi = min(0,values.min()),max(0,values.max())
    span = hi-lo
    ax.set_xlim(lo-.205*span,hi+.225*span)
    ax.set_ylim(6.5,-.5)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x",labelsize=9,labelcolor=gray,length=0,pad=6)
    for j in range(4):
        ax.axhspan(2*j-.5,2*j+1.5,color=["#edf4f7","#f7f9fb"][j%2],lw=0)
    ax.axvline(0,color="#88a1b0",lw=1)
    for i,pair in enumerate(values):
        shifts = [i-.12,i+.12]
        ax.plot(pair,shifts,color="#97afbe",lw=1.6)
        for j,(val,symbol,color) in enumerate(zip(pair,["o","D"],[old,new])):
            ax.plot(val,shifts[j],marker=symbol,color=color,ms=6.2)
            right = val>pair[1-j] or (val==pair[1-j] and j==1)
            ax.annotate(f"{val:+.{digits}f}",(val,shifts[j]),xytext=(7 if right else -7,0),
                        textcoords="offset points",color=color,fontsize=9.4,va="center",
                        ha="left" if right else "right",
                        bbox=dict(facecolor=["#edf4f7","#f7f9fb"][(i//2)%2],alpha=.91,edgecolor="none",pad=.2))
for i,(_,t) in enumerate(order):
    y=.211+.465*(6.5-i)/7
    label(.035,y+.012,methods[i//2],10.1,ink,True)
    label(.035,y-.016,"树教师" if t=="tree" else "深度教师",8.8,gray)
label(.035,.101,"左图正值表示训练目标偏好完整蒸馏学生，负值表示更偏好共享学生。左图的代数扣项与右图的概率投影分开计算。",9.8,gray)
label(.035,.051,"右图零线为保留逐窗真类概率的共享方案 H。四库共 61 人，固定 30 轮。每位受试者先平均种子，再按人等权。",9.8,gray)
fig.savefig(root/"projection.png")
fig.savefig(root/"projection.pdf")
