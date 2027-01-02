"""Six paired seeds. Fixed-model intervals do not cover a new run or dataset."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
data=pd.read_csv(D/'sensitivity.csv').query("stage=='six'").set_index(['group','pair'])
rows=[('CE_max-CE','普通学生换最大池化'),('LS10_max-LS10','LS10 换最大池化'),
      ('P6_max-P6','Prior6 换最大池化'),('P6_max-CE_max','最大池化 · Prior6 对普通学生'),
      ('P6_max-LS10_max','最大池化 · Prior6 对 LS10'),
      ('P6J-P6','拼接池化 · 追加时序监督'),('P6J_max-P6_max','最大池化 · 追加时序监督')]
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'font.size':11,'text.color':'#193048','ytick.color':'#193048','xtick.color':'#536d81'})
fig,axes=plt.subplots(1,3,figsize=(13.2,5.85))
fig.subplots_adjust(left=.236,right=.985,bottom=.17,top=.735,wspace=.09)
fig.text(.026,.90,'最大池化和时序监督，各自贡献了多少？',size=19,weight='bold')
fig.text(.026,.825,'六颗配对种子  /  跨人四折  /  1,200 步  /  逐人宏 F1 差值（百分点）',color='#506a7b')
low=np.floor(data.loc[(slice(None),[r[0] for r in rows]),'lo'].min()-.2)
high=np.ceil(data.loc[(slice(None),[r[0] for r in rows]),'hi'].max()+.2)
for j,(ax,lib,title) in enumerate(zip(axes,['MOT','WISDM','MW'],['MotionSense   24 人','WISDM   48 人','两库等权'])):
    ax.set_title(title,loc='left',weight='bold',size=12,pad=10)
    ax.set(xlim=(low,high),ylim=(-.53,6.58),yticks=range(6,-1,-1))
    ax.set_yticklabels([r[1] for r in rows] if j==0 else [])
    ax.set_xticks(np.arange(low,high+1))
    ax.axhspan(1.5,3.5,color='#f0f5f8')
    ax.axvline(0,color='#92a4b4',lw=1,ls='--')
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e8edef')
    for i,(key,_) in enumerate(rows):
        y=6-i
        row=data.loc[lib,key]
        col=('#27838b' if i<3 else '#315fa1') if i<5 else '#ac5329'
        ax.hlines(y,row.lo,row.hi,color=col,lw=2)
        ax.scatter(row.F1,y,color=col,s=33,zorder=3)
        ax.text(row.F1,y+.16,f'{row.F1:+.2f}',ha='center',va='bottom',fontsize=9.5,color=col,weight='bold')
    ax.tick_params(length=0,pad=7)
    for spine in ax.spines.values():spine.set_visible(False)
fig.text(.027,.038,'横线为固定训练结果下、库内按人配对重抽的 95% 区间。前两颗种子用于探索，随后追加原方案的其余四颗。',color='#536d81',size=10)
fig.savefig(D/'pooling.png',dpi=150)
