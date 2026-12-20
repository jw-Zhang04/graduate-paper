"""Two paired increments, with a shared scale per metric."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

here = Path(__file__).resolve().parent
s = pd.read_csv(here/"results/summary.csv")
s = s[s.endpoint!="selected"].set_index(["dataset","teacher","contrast"],verify_integrity=True)
rows = [(ds,tag,label+" · "+t) for ds,label in [("USC","USC-HAD"),("MOT","MotionSense"),
          ("REALDISP","REALDISP")] for tag,t in [("tree","树"),("deep","深度")]]
rows += [("PAMAP2","tree","PAMAP2 · 树"),("UCI","cnn","UCI HAR · 原重建"),
         ("UCI_BN","cnn","UCI HAR · 重估统计量")]
assert len(s)==len(rows)*3
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
fig = plt.figure(figsize=(12,7.1),dpi=150)
ax = fig.add_axes([.04,.182,.92,.60])
ax.set(xlim=(0,1),ylim=(8.65,-.6))
ax.axis("off")
ink,sub,green,red = "#143149","#4c6577","#007864","#b44729"
def label(x,y,title,c=ink,sz=11,align="left",bold=False):
    ax.text(x,y,title,ha=align,va="center",fontsize=sz,color=c,
            fontweight="bold" if bold else "normal")
label(0,-2.85,"同一动作的其他类别分数，在哪一步改变了分类效果？",sz=18,bold=True)
label(0,-2.12,"每窗真类概率保持不变。两步依次恢复训练者之间、同一训练者不同窗口之间的差异。",sub,11)
for x,h in [(.38,"第一步   按训练者和动作共享"),(.714,"第二步   恢复逐窗分配")]:
    label(x,-1.45,h,ink,11,"center",True)
    label(x-.101,-.86,"条件余弦差",sub,10,"center")
    label(x+.059,-.86,"宏 F1 差（点）",sub,10,"center")
label(.006,-.86,"数据集与教师",sub,10)
label(.956,-.86,"总 F1 差",sub,10,"center")
for i in (0,2,4,6,7):
    bottom = i+(.46 if i==6 else 1.46)
    ax.axhspan(i-.46,bottom,color="#f9f2e8" if i==7 else ("#edf4f7" if i%4==0 else "#f7f9fb"),lw=0)
for x in (.38,.714):
    ax.vlines(x-.041,-.46,8.46,color="#c9d6de",lw=.8)
ax.vlines(.893,-.46,8.46,color="#c9d6de",lw=.8)
max_abs = s.F1.abs().max()
for i,(ds,tag,title) in enumerate(rows):
    label(.006,i,title,sz=10.4,bold=True)
    for x,pair in [(.38,"Hu-H"),(.714,"E-Hu")]:
        row = s.loc[ds,tag,pair]
        label(x-.101,i,f"{row.matched_conditional_cos:+.4f}",ink,10.8,"center")
        val = row.F1
        color = green if val>=0 else red
        ax.barh(i,.057*val/max_abs,.34,left=x+.026,color=color,zorder=3)
        label(x+.123,i,f"{val:+.3f}",color,11,"center",True)
    total = s.loc[(ds,tag,"E-H"),"F1"]
    label(.956,i,f"{total:+.3f}",ink,11.2,"center",True)
for x in (.38,.714):
    ax.vlines(x+.026,-.46,8.46,color="#92a4af",lw=.9,zorder=4)
label(0,9.24,"按未见人等权。绿色为宏 F1 上升，砖红色为下降，两步差值之和等于完整分数相对按动作共享其余比例的差值。",sub,9.7)
label(0,9.82,"上七行用相同的三轴轻量学生和 30 轮预算。浅黄色两行复用同一 UCI 测试集，使用另一种六轴学生，只作训练诊断。",sub,9.7)
fig.savefig(here/"mechanism.png",facecolor="white")
