"""Display paired changes for the same recordings, with and without the person in training."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
s = pd.read_csv(root/"results/summary.csv")
s = s[(s.endpoint=="30")&(s.contrast=="Hu-H")].set_index(["dataset","teacher","role"])
rows = [(d,t) for d in ("USC","MOT") for t in ("tree","deep")]
assert len(s)==12 and s.index.is_unique
ink,grey,blue,orange = "#112f45","#506579","#155f91","#b45116"
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
fig = plt.figure(figsize=(12,5.9),dpi=145)
def text(x,y,s,c=ink,n=11,b=False,ha="left"):
    fig.text(x,y,s,color=c,fontsize=n,weight="bold" if b else "normal",ha=ha,va="center")
text(.038,.927,"教师按人细化分数后，学生对熟悉和陌生用户的分类表现如何？",n=18,b=True)
text(.038,.849,"比较相同的独立录制。每窗真类概率不变，其他类别从按动作共享改为按人和动作共享。",grey)
text(.038,.761,"●  见过本人的其他录制",blue,10.8,True)
text(.245,.761,"●  没见过本人",orange,10.8,True)
for i,(ds,t) in enumerate(rows):
    y = .243+.37*(3-i)/3
    text(.038,y+.017,"USC-HAD" if ds=="USC" else "MotionSense",ink,11,True)
    text(.038,y-.023,"树教师" if t=="tree" else "深度教师",grey,9.4)
for x,field,scale,title in [(.19,"match",1000,"本人相对同伴的距离优势变化（× 1,000）"),
                            (.60,"F1",1,"宏 F1 变化（点）")]:
    ax=fig.add_axes([x,.181,.342,.494])
    means = np.array([[s.loc[d,t,r][field]*scale for r in ("seen","unseen")] for d,t in rows])
    a,b = min(0,means.min()),max(0,means.max())
    assert b>a
    text(x+.171,.701,title,ink,11.4,True,"center")
    ax.set(xlim=(a-.21*(b-a),b+.27*(b-a)),ylim=(3.5,-.5),yticks=[])
    ax.axhspan(-.5,1.5,color="#eef4f7",lw=0)
    ax.axhspan(1.5,3.5,color="#f8fafb",lw=0)
    ax.axvline(0,color="#93a6b5",lw=1)
    for i,values in enumerate(means):
        ax.plot(values,[i-.14,i+.14],color="#b4c6d0",lw=2)
        for j,(v,y,c) in enumerate(zip(values,[i-.14,i+.14],[blue,orange])):
            ax.plot(v,y,"o",color=c,ms=7)
            left = v<values[1-j]
            ax.annotate(f"{v:+.2f}" if field=="match" else f"{v:+.3f}",(v,y),
                        xytext=(-8 if left else 8,0),textcoords="offset points",
                        ha="right" if left else "left",va="center",color=c,fontsize=10.4,
                        bbox=dict(facecolor="#eef4f7" if i<2 else "#f8fafb",edgecolor="none",pad=.2))
    ax.tick_params(axis="x",colors=grey,labelsize=9,length=0,pad=4)
    ax.spines[:].set_visible(False)
text(.038,.085,"左图比较学生输出与两组教师分数的平方距离。正值表示相对同一动作的同组其他人，学生更贴近教师给本人的分数。",grey,9.6)
text(.038,.040,"右图正值表示分类改善。固定 30 轮，各模型先独立计分，再在每人内平均模型和六个种子。两个库分别有 14 人和 24 人。",grey,9.6)
fig.savefig(root/"transfer.png",facecolor="white")
