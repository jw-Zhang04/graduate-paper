"""Summarize both spacing criteria from the public table."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
d = pd.read_csv(root/"geometry.csv").groupby("panel").mean().loc[["MOT","WISDM","KU","AICOS","strong","deep"]]
names = ["MotionSense", "WISDM", "KU-HAR", "AICOS-HAR", "MotionSense", "WISDM"]
ink, gray, orange, teal = "#152e43", "#4a6376", "#bd5727", "#00766c"
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"], "font.size":12,
                     "text.color":ink, "xtick.color":gray, "axes.unicode_minus":False})
fig, (left,right) = plt.subplots(1,2,figsize=(12,6.3))
fig.subplots_adjust(left=.225,right=.962,wspace=.18,top=.72,bottom=.16)
fig.text(.035,.91,"保持相同的最低真类概率，哪些间距得到了保留？",fontsize=19,weight="bold")
fig.text(.035,.84,"M   最大化最差保留率",color=orange,weight="bold")
fig.text(.32,.84,"等方差解   同时保留 P2 的非真类总量方差",color=teal,weight="bold")
for ax, title, bounds, ticks in [(left,"最差保留率相对 P2 提高多少（百分点）",(-.5,19),[0,5,10,15]),
                                 (right,"平均间距相对 P2 变化多少（%）",(-20,7),[-15,-10,-5,0,5])]:
    ax.set(xlim=bounds,ylim=(-.55,5.55),yticks=[],xticks=ticks)
    ax.set_title(title,loc="left",fontsize=13,pad=10)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e5ebef")
    ax.tick_params(length=0,pad=7,labelsize=10)
    ax.axvline(0,color="#7f96a5",lw=1)
    ax.axhline(1.5,color="#c9d6df",lw=1)
    for i, name in enumerate(names):
        row, y = d.iloc[i], 5-i
        if ax is left:
            for x, label in [(-.6,"树教师" if i<4 else "深度教师"),(-.37,name)]:
                ax.text(x,y,label,transform=ax.get_yaxis_transform(),va="center",fontsize=11)
        for key, color, dy in [("M",orange,.172), ("V",teal,-.172)]:
            val = 100*(row[key+"_min"]-row.P2_min if ax is left else row[key+"_gap"]-1)
            ax.barh(y+dy,val,height=.235,color=color)
            ax.text(val+(.35 if val>0 else -.35),y+dy,f"{val:+.2f}",ha="left" if val>0 else "right",
                    va="center",fontsize=9.5,color=color)
fig.text(.035,.045,"间距按混合后的普通对数赔率计算。每组使用真实训练权重，组与配置等权。图中没有学生识别成绩。",color=gray,fontsize=11)
fig.savefig(root/"spacing.png",dpi=135)
