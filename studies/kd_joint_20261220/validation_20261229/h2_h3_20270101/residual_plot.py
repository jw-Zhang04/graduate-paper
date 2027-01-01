"""Render a single offline evidence figure from the exported subject statistics."""
from pathlib import Path
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
D=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'font.size':11,'text.color':'#1b3343','axes.labelcolor':'#30495a',
                     'xtick.color':'#30495a','ytick.color':'#30495a'})
d=pd.read_csv(D/'residual_position.csv')
z=pd.read_csv(D/'residual_trim.csv')
fig,axes=plt.subplots(1,2,figsize=(13,5.6))
fig.subplots_adjust(left=.07,right=.97,bottom=.23,top=.75,wspace=.26)
fig.text(.04,.91,'下楼误判集中在哪里？',weight='bold',size=20)
fig.text(.04,.83,'MotionSense    /    24 人    /    6.8K 普通学生    /    固定 1,200 步，六种子先平均',color='#526770')
a,b=axes
x=np.arange(6)
for ax in axes:
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#9eb2be')
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color='#dae3e7',lw=.8)
    ax.set_axisbelow(True)
red='#bb492b';teal='#00766d'
a.axvspan(2.5,5.45,color='#fff0db',alpha=.75,zorder=-1)
for trial,col in [('1',red),('2',teal)]:
    s=d[(d.trial==trial)&(d.field=='to_walk')].set_index('section').loc[['end_'+str(j) for j in range(5,-1,-1)]]
    a.plot(x,s['mean'],color=col,lw=2.5,marker='o',label='第 '+trial+' 次下楼')
a.text(3,50,'45.83%',ha='center',color=red,weight='bold')
a.text(4.88,9,'最后 3 窗',ha='right',color='#965524')
a.set(ylim=(-3,60),xlim=(-.3,5.45),xticks=x,xticklabels=['倒数6','倒数5','倒数4','倒数3','倒数2','末窗'],yticks=np.arange(0,61,15))
a.set_title('A   真实标签为下楼，判成平走的比例（%）',loc='left',pad=14,fontsize=12)
a.legend(frameon=False,loc='upper left')
b.axhline(0,color='#506475',lw=1)
for feat,color,off,lab in [('fit',red,-.08,'刚体拟合度'),('vfrac',teal,.08,'残差竖直占比')]:
    r=z[(z.trial=='both')&(z.field=='CE')&(z.feature==feat)&(z.split=='later')].sort_values('trim')
    b.errorbar(r.trim+off,r['mean'],yerr=[r['mean']-r.lo,r.hi-r['mean']],capsize=3,lw=1.8,color=color,marker='o',label=lab)
b.set(ylim=(-16,20),yticks=[-15,-10,-5,0,5,10,15,20],xticks=range(5),xlim=(-.4,4.4))
b.set_title('B   高组减低组的下楼召回差（百分点）',loc='left',pad=14,fontsize=12)
b.legend(frameon=False,loc='upper right')
a.set_xlabel('距录制末端的位置（每窗 2 秒）',labelpad=10)
b.set_xlabel('敏感性分析中每次录制暂不计入的末窗数',labelpad=10)
fig.text(.04,.046,'B 在每次录制后半段内重新等分高低组。误差线为按人配对重抽的 95% 描述区间。所有窗口均保留在主分析中。',fontsize=10,color='#526770')
fig.savefig(D/'residual_summary.png',dpi=155)
