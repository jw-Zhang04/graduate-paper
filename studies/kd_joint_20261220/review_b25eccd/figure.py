"""Three paired contrasts. Each axis has its own units and independent zero."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

here = Path(__file__).resolve().parent
src = here/"results"
ink,grey,green,orange = "#172f46","#496478","#00726a","#a44828"
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"pdf.fonttype":42})
fig = plt.figure(figsize=(12.8,5.55),dpi=150)
fig.text(.032,.892,"真实人员分组抑制了固定偏好，跨人分类收益仍不稳定",fontsize=18,color=ink,weight="bold")
fig.text(.032,.812,"真实组 P 减对照组。左、中两图使用同一批独立录制，右图使用全部可区分真实与随机分组的未见人员。",fontsize=11.2,color=grey)
for j,(name,title,subtitle) in enumerate([
        ("response","训练见过此人","偏好响应差 × 1,000   ·   38 人"),
        ("unseen","训练未见此人","偏好响应差 × 1,000   ·   同 38 人"),
        ("f1","未见人员分类","宏 F1 点差   ·   55 人")]):
    left = .221+.262*j
    ax = fig.add_axes([left,.23,.228,.355])
    fig.text(left,.698,title,color=ink,weight="bold",fontsize=12.5)
    fig.text(left,.636,subtitle,color=grey,fontsize=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=9.5,labelcolor=grey)
    ax.set_yticks([])
    ax.set_ylim(-.48,2.72)
    ax.set_xlim((-20,5) if j!=2 else (-.85,.85))
    ax.set_xticks([-20,-15,-10,-5,0,5] if j!=2 else [-.8,-.4,0,.4,.8])
    ax.axvline(0,color="#8599a9",lw=1,ls="--")
    data = pd.read_csv(src/(name+".csv"),index_col=0)
    for i,(pair,label) in enumerate([("P-F","只按打分折分组 F"),("P-R","折内随机分组 R"),("P-T","随机分组并匹配 KL 量 T")]):
        y = 2-i
        m,lo,hi = data.loc[pair,["mean","low","high"]]*(1000 if j!=2 else 1)
        if not j:
            fig.text(.032,.23+.355*(y+.48)/3.2,label,color=ink,fontsize=10.6,va="center")
        c = orange if j==2 else green
        ax.hlines(y,lo,hi,lw=2.3,color=c)
        ax.scatter(m,y,s=49,color=c,zorder=3)
        ax.text(m,y+.19,format(m,"+.3f" if j==2 else "+.2f"),color=c,ha="center",fontsize=10,weight="bold")
fig.text(.032,.095,"响应差为负，表示真实组沿教师固定偏好方向的加分更少。宏 F1 点差为正，表示真实组分类更好。",color=ink,fontsize=10.2)
fig.text(.032,.04,"横线为按库抽人、六个配对种子共同重抽的 95% 描述区间。中图是事后分析。外折训练数据重叠。",color=grey,fontsize=9.6)
for ext in ("png","pdf"):
    fig.savefig(here/("grouping."+ext))
