"""Show paired effects and their exact F1 contributions on the independent cohort."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parent
effects = pd.read_csv(ROOT/"results"/"effects.csv")
effects = effects[effects.endpoint=="30"].set_index(["contrast","teacher"])
changes = pd.read_csv(ROOT/"results"/"changes.csv").set_index(["contrast","teacher","change"]).sort_index()
ink,muted,green,blue,rust = "#142f46","#4a6275","#007768","#345aab","#ae471a"
font = next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei")
             if f in font_manager.get_font_names()),"sans-serif")
plt.rcParams.update({"font.family":font,"text.color":ink,"xtick.color":muted,
                     "axes.unicode_minus":False,"font.size":11})
fig = plt.figure(figsize=(12,9.4))
text = fig.text
text(.045,.941,"逐窗分数让学生更像教师，也让它多认对了吗？",fontsize=20,weight="bold")
text(.045,.897,"REALDISP   /   17 人按人留出，6 个配对种子，第 30 轮。横线为按人重抽的 95% 描述区间。",color=muted)
pairs = {"E-D":"逐窗分数 − 类别共享","E-SU":"原配 − 同人同类换分",
         "E-H":"逐窗分数 − 只保留真类差异","H-Rb":"只保留真类差异 − 只保留其余差异"}
tags = {"tree":("树教师",green),"deep":("深度教师",blue)}
rows = [(key,tag) for key in pairs for tag in tags]
for x,k,label,fmt in [(.353,"cos","类内余弦差    越右越像教师","+.4f"),(.685,"f1","宏 F1 差    越右分类越好（点）","+.2f")]:
    ax = fig.add_axes([x,.47,.211,.336])
    text(x,.831,label,fontsize=12,weight="bold")
    ax.set(ylim=(7.5,-.5),yticks=[])
    ax.spines[["top","left","right"]].set_visible(False)
    ax.spines["bottom"].set_color("#cad7e1")
    ax.axvline(0,lw=1,color="#8198aa")
    if k=="f1":
        ax.axvline(1,lw=1,ls="--",color="#bb7744")
    for i,(key,tag) in enumerate(rows):
        title,color = tags[tag]
        row = effects.loc[key,tag]
        if i in (2,4,6):
            ax.axhline(i-.5,lw=.8,color="#e5edf2")
        ax.hlines(i,row[k+"_low"],row[k+"_high"],lw=2,color=color)
        ax.scatter(row[k],i,s=43,color=color,zorder=3)
        y = .806-(i+.5)*.042
        text(x+.272,y,format(row[k],fmt),va="center",ha="right",color=color)
        if k=="cos":
            if not i%2:
                text(.045,y-.021,pairs[key],size=10.6,va="center")
            text(.315,y,title,va="center",ha="right",color=color,size=10)
    ax.locator_params(axis="x",nbins=5)
    ax.tick_params(labelsize=10)
text(.045,.382,"一次改判怎样影响宏 F1？",fontsize=16,weight="bold")
text(.045,.348,"前三列各列出改判次数及其对宏 F1 的贡献。两次都错但改猜另一类，也会改变该类的精确率。",color=muted,size=10.5)
cols = [(.045,"比较"),(.402,"纠正"),(.596,"新增错误"),(.789,"错换另一类"),(.956,"净变化")]
for x,title in cols:
    text(x,.299,title,color=muted,ha="left" if x==.045 else "right",weight="bold")
for i,(key,tag) in enumerate((k,t) for k in ("E-D","E-H") for t in tags):
    y = .25-i*.047
    title,color = tags[tag]
    fig.add_artist(plt.Line2D([.045,.956],[y+.029]*2,color="#dce5eb",lw=.8))
    text(.045,y,f"{key}    {title}",color=color)
    for (x,_),group,c in zip(cols[1:],["fixed","lost","other_error"],[green,rust,muted]):
        entry = changes.loc[key,tag,group]
        text(x,y,f"{entry.n:.0f} 次    {entry.sum_f1:+.3f}",color=c,ha="right")
    text(.956,y,f"{effects.loc[(key,tag),'f1']:+.3f}",ha="right",weight="bold")
text(.045,.041,"E 为逐窗分数，D 为类别共享，H 只保留真类概率的逐窗差异。虚线为事先约定的 +1 点参照。各行共 2,021 窗 × 6 种子。",size=10,color=muted)
fig.savefig(ROOT/"realdisp.png",dpi=155,facecolor="white")
