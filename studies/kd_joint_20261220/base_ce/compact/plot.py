"""Plot paired changes and held-person validation loss from the verified tables."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
out = base/"results"
names = {"USC":"USC-HAD","MOT":"MotionSense","REALDISP":"REALDISP","PAMAP2":"PAMAP2"}
navy,teal,orange = "#183551","#027869","#BA4B2E"
mpl.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"text.color":navy,
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
    "axes.edgecolor":"#D7E0E9","xtick.color":navy,"ytick.color":navy})
fig,axes = plt.subplots(2,4,figsize=(13.2,6.7),sharey="row")
fig.subplots_adjust(top=.814,bottom=.129,left=.065,right=.975,wspace=.16,hspace=.88)
fig.text(.04,.938,"相对上一版，哪些人的分类表现提高了？",fontsize=16,weight="bold")
fig.text(.969,.942,"全窗口训练 · 每条代表一人，先平均配对种子",fontsize=10,ha="right")
fig.text(.04,.457,"何时停止训练？",fontsize=15,weight="bold")
df = pd.read_csv(out/"changes.csv").query("contrast=='dense-archive'")
for j,(ds,title) in enumerate(names.items()):
    a,b = axes[:,j]
    d = np.sort(df.loc[df.ds==ds,"delta"])
    a.set_title(title,fontsize=13,weight="bold",pad=12)
    a.axhline(0,color=navy,lw=.8)
    a.bar(np.arange(len(d)), d, width=.82, color=np.where(d>=0,teal,orange))
    a.set_xticks([])
    a.text(.5,-.17,f"均值 {d.mean():+.2f} 点     {(d>0).sum()}/{len(d)} 人提高",
           ha="center",transform=a.transAxes,size=11)
    curves = pd.read_csv(out/ds/"curves.csv").query("h==-1")
    stops = pd.read_csv(out/ds/"selection.csv").query("h==-1").set_index("pool")
    for key,label,color in [("indexed","原抽样上限，覆盖全部录制","#687F99"),("dense","全部窗口",teal)]:
        z = curves[curves.pool==key]
        s = stops.loc[key]
        b.plot(z.step,100*(z.val_nll/s.val_nll-1),label=label,color=color,lw=2)
        b.scatter(s.step,0,c=color,s=53,edgecolor="white",linewidth=.7,zorder=5)
    b.set_xticks(np.arange(4)*int(z.step.max()//3))
    b.set_xlabel("参数更新步数",fontsize=9)
    for parent in a,b:
        parent.tick_params(length=0,labelsize=9,pad=4)
        parent.grid(axis="y",color="#E2E8EE")
        parent.set_axisbelow(True)
axes[0,0].set_ylabel("未见人宏 F1 变化（点）")
axes[1,0].set_ylabel("相对所选点的损失变化（%）")
fig.legend(*axes[1,0].get_legend_handles_labels(),loc="center right",ncol=2,
           frameon=False,bbox_to_anchor=(.976,.473),fontsize=11)
fig.text(.04,.026,"下图以各自全员重训所选步数的验证 NLL 为基准，圆点为所选步数。各外折单独选步，测试人员不参与。",fontsize=10)
fig.savefig(base/"comparison.png",dpi=140,facecolor="white")
