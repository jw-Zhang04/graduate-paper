"""One panel for the training mechanism, one for generalization to held-out people."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

here = Path(__file__).resolve().parent
src = here/"results"
keys = ["dataset","teacher"]
order = [(ds,t) for ds in ["USC","MOT","REALDISP","PAMAP2"]
         for t in (["tree"] if ds=="PAMAP2" else ["tree","deep"])]
train = pd.read_csv(src/"training_changes.csv").query("subset=='raised' and contrast=='Q-P'")
m = train[["direct","actual"]].mul(train.n,axis=0).groupby([train[k] for k in keys]).sum()
m = m.div(train.groupby(keys).n.sum(),axis=0).loc[order]
perf = pd.read_csv(src/"levels.csv").query("endpoint=='30'").pivot(index=keys,columns="arm",values="F1")
score = perf[["E","P","Q"]].sub(perf.H,axis=0).loc[order]
colors = ["#142f45","#465f74","#9e4b2d","#006c65","#3677b2"]
ink,gray,rust,teal,blue = colors
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"pdf.fonttype":42})
fig = plt.figure(figsize=(12.5,7.45),dpi=145)

def label(x,y,t,size=10.3,c=ink,b=False,align="left"):
    fig.text(x,y,t,fontsize=size,color=c,weight="bold" if b else "normal",va="center",ha=align)

label(.036,.943,"限制教师给竞争动作加分，学生能多认对多少动作？",17.7,b=True)
label(.036,.879,"固定真类概率，逐步限制其余分数的分配。先看训练时改变了哪一个分数差，再看未见用户的分类。",11.1,gray)
label(.187,.788,"训练窗口   ·   加入上限后的间隔变化",11.5,b=True)
label(.187,.73,"■  相对预先指定的竞争者",9.8,blue,True)
label(.398,.73,"■  相对最强错误动作",9.8,teal,True)
label(.651,.788,"未见用户   ·   相对共享 H 的宏 F1（点）",11.5,b=True)
base,height = .236,.446
ax = fig.add_axes([.188,base,.395,height])
lo,hi = min(0,m.min().min()),max(0,m.max().max())
span = hi-lo
ax.set_xlim(lo-.20*span,hi+.24*span)
ax.set_ylim(6.5,-.5)
ax.set_yticks([])
ax.spines[:].set_visible(False)
ax.tick_params(axis="x",length=0,labelsize=9,labelcolor=gray,pad=7)
ax.axvline(0,color="#688397",lw=.9)
xs = [.693,.804,.914]
for x,t in zip(xs,["完整 E","去固定奖励 P","再加上限 Q"]):
    label(x,.73,t,9.6,gray,True,"center")
for j,(_,teacher) in enumerate(order):
    y = base+height*(6.5-j)/7
    shade = ["#edf4f7","#f7f9fb"][(j//2)%2]
    rect = plt.Rectangle((.029,y-height/14),.941,height/7,transform=fig.transFigure,
                         facecolor=shade,edgecolor="none",zorder=-5)
    fig.add_artist(rect)
    ds = ["USC-HAD","MotionSense","REALDISP","PAMAP2"][j//2]
    label(.041,y+.011,ds,10.3,ink,True)
    label(.041,y-.014,"树教师" if teacher=="tree" else "深度教师",8.6,gray)
    for v,offset,c in zip(m.iloc[j],[-.18,.18],[blue,teal]):
        ax.barh(j+offset,v,.235,color=c)
        ax.annotate(f"{v:+.4f}",(v,j+offset),xytext=(5 if v>=0 else -5,0),
                    ha="left" if v>=0 else "right",va="center",textcoords="offset points",
                    fontsize=9,color=c)
    for x,v in zip(xs,score.iloc[j]):
        label(x,y,f"{v:+.2f}",11,teal if v>0 else rust,True,"center")
ax.patch.set_alpha(0)
label(.036,.125,"左侧只看 P 给指定竞争者加分的训练窗口，按窗口计算 Q 减 P 的平均 logit 间隔变化。两种间隔都以真类分数减去对手分数。",9.9,gray)
label(.036,.067,"右侧按人留出并固定训练 30 轮。正值代表超过共享比例 H。每个数据集和教师组合内先平均种子，再按受试者等权。",9.9,gray)
for ext in ["png","pdf"]:
    fig.savefig(here/f"boundary.{ext}")
