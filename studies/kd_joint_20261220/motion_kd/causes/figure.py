"""Plot observed changes, without transformed test inputs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for font in ("msyh.ttc","msyhbd.ttc"):
    path = Path("C:/Windows/Fonts")/font
    if path.exists():
        font_manager.fontManager.addfont(str(path))
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"pdf.fonttype":42,
                     "font.size":11,"text.color":"#173247","axes.unicode_minus":False})
stats = pd.read_csv(HERE/"results/decomposition.csv").query("endpoint=='common'")
changes = pd.read_csv(HERE.parent/"results/action_changes.csv").query("endpoint=='common' and not fixed")
names = ["std","sit","ups","dws","wlk","jog"]
labels = ["站立","坐姿","上楼","下楼","行走","慢跑"]
fig,axes = plt.subplots(2,2,figsize=(12.3,7.7),gridspec_kw={"width_ratios":[1.2,1]})
fig.subplots_adjust(left=.15,right=.975,bottom=.15,top=.79,hspace=.26,wspace=.25)
fig.text(.052,.913,"模仿指标下降和新增错误，来自哪些动作？",size=20,weight="bold")
fig.text(.053,.86,"MotionSense   /   相同训练步数   /   完整逐窗蒸馏 E 相对共享非真类比例 H   /   六个配对种子",color="#486375")
fig.text(.15,.805,"各动作对余弦变化的贡献",weight="bold",size=12)
fig.text(.645,.805,"新增错误次数（按真实动作）",weight="bold",size=12)
pos = np.arange(6)
for row,u in enumerate([7,24]):
    left,right = axes[row]
    for ax in [left,right]:
        ax.set_ylim(5.6,-.6)
        ax.set_yticks(pos,labels)
        ax.tick_params(length=0,pad=7,labelcolor="#365063")
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.axhspan(-.48,.48,color="#edf3f6",zorder=-1)
    v = stats[stats.person==u].set_index("action").loc[names,"cos_part_delta"].to_numpy()
    count = changes[changes.person==u].truth.value_counts().reindex(names,fill_value=0).to_numpy()
    assert count.sum()==(18 if u==7 else 22)
    left.set_xlim(-.061,.044)
    left.axvline(0,color="#8497a1",lw=1)
    left.barh(pos,v,height=.53,color=np.where(v<0,"#236291","#148578"))
    right.set_xlim(-.15,20)
    right.barh(pos,count,height=.53,color="#cd5a2c")
    for i,(x,n) in enumerate(zip(v,count)):
        left.text(x+(-.0013 if x<0 else .0013),i,f"{x:+.4f}",va="center",ha="right" if x<0 else "left",size=10)
        right.text(n+.35,i,str(n),va="center",color="#943913" if n else "#8197a3")
    fig.text(.032,.633-row*.357,f"{u} 号",size=14,weight="bold",va="center")
fig.text(.052,.079,"左图各项相加为每人的条件余弦变化。右图仅统计 H 正确而 E 判错的窗次，同一窗口可在不同种子下重复计数。",size=10,color="#486375")
fig.text(.052,.038,"站立的余弦贡献在两人身上均为最负，但两人的真实站立窗口在 H 和 E 下全部判对。",size=10,color="#486375")
for ext in ("png","pdf"):
    fig.savefig(HERE/f"actions.{ext}",dpi=135)
