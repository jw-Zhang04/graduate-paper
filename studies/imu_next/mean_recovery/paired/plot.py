from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
P=Path(__file__).resolve().parent
reg=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink='#193754'
fig=plt.figure(figsize=(11,7),facecolor='white')
def label(x,y,s,size=11,color=ink,strong=False):
    fig.text(x,y,s,va='center',fontsize=size,fontproperties=bold if strong else reg,color=color)
label(.055,.94,'同源信号多纠正了哪些错误？',20,strong=True)
label(.055,.878,'每点代表一位两组均有判决的参与者。比较前后两半种子中，A 组减 B 组的净纠正率（百分点）。',11)
data=pd.read_csv(P/'individual.csv')
for i,(ds,title) in enumerate([('phone','手机  ·  20 + 20 个种子'),('usc','USC-HAD  ·  15 + 15 个种子')]):
    d=data[data.dataset==ds].dropna(subset=['net'])
    x,y=d.first_half,d.last_half
    signs=(x.gt(0)&y.gt(0),x.lt(0)&y.lt(0))
    start=.092+i*.466
    label(start,.805,title,13,strong=True)
    ax=fig.add_axes([start,.257,.383,.483])
    lim=60 if i==0 else 20
    ticks=[-lim,-lim/2,0,lim/2,lim]
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xticks=ticks,yticks=ticks)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=9,pad=5,colors='#475769')
    ax.grid(color='#e4ebee')
    ax.axvline(0,color='#889bab',lw=1)
    ax.axhline(0,color='#889bab',lw=1)
    ax.plot(ticks,ticks,ls='--',color='#b2bdc7')
    for color,ok in zip(['#087B73','#be4d24','#657387'],[*signs,~(signs[0]|signs[1])]):
        ax.scatter(x[ok],y[ok],color=color,edgecolor='white',s=54,zorder=3,alpha=.88)
    ax.set_xlabel('前半种子',fontproperties=reg,color=ink)
    if not i:ax.set_ylabel('后半种子',fontproperties=reg,color=ink)
    assert max(x.abs().max(),y.abs().max())<lim
    counts=[signs[0].sum(),signs[1].sum(),len(d)-signs[0].sum()-signs[1].sum()]
    for n,(t,c,k) in enumerate(zip(['两半均正','两半均负','变号或平'],['#087B73','#be4d24','#657387'],counts)):
        label(start+.137*n,.145,t+'  '+str(k),10,c,True)
label(.055,.083,'A 组仅用加速度时去均值判错、补回方向判对，B 组两种处理均错。净纠正率由去均值融合模型的错转对减对转错计算。',9)
label(.055,.044,'叶 5，高共享。手机 44/50 人可比较，USC-HAD 14/14 人可比较。坐标刻度不同。种子分半检验拟合稳定性，未增加用户数。',9)
fig.savefig(P/'people.png',dpi=140)
