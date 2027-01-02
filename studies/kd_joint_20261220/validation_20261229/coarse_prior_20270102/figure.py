"""Off-diagonal supervision for one action, and two-library performance."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
src=D.parent/'runs/prior_time_20270102'
p=np.mean([np.load(f)['prior'].astype(float) for f in src.glob('MOT_*_inputs.npz')],axis=0)
# MotionSense true walk: columns down, up, run, sit, stand.
w=p[2,[0,1,3,5,4]]*100
rows=np.array([[10/6]*5,[25/9]*3+[0]*2,[w[:3].mean()]*3+[w[3:].mean()]*2,w])
np.testing.assert_allclose(rows.sum(1),100/12,atol=1e-5)
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':11,'axes.unicode_minus':False,
                     'text.color':'#143047','ytick.color':'#143047','xtick.color':'#143047'})
fig,(left,right)=plt.subplots(1,2,figsize=(12.8,4.85),gridspec_kw={'width_ratios':[1.14,1]})
fig.subplots_adjust(left=.119,right=.98,bottom=.19,top=.68,wspace=.19)
fig.text(.026,.895,'一段平走，应该给下楼、跑步和坐姿各留多少概率？',weight='bold',size=18)
fig.text(.026,.80,'左图只看 MotionSense 的平走标签，真类均为 91.67%。右图计入所有动作，按受试者和数据集分别等权。',color='#49657b')
left.imshow(rows,aspect='auto',cmap='Blues',vmin=0,vmax=4.5)
left.set_xticks(range(5),['下楼','上楼','跑步','坐','站'])
left.set_yticks(range(4),['均匀平滑 LS10','无教师分组','教师给组总量','完整 Prior6'])
left.xaxis.tick_top()
for i,j in np.ndindex(rows.shape):
    left.text(j,i,f'{rows[i,j]:.2f}%',color='#ffffff' if rows[i,j]>2.45 else '#153756',ha='center',va='center')
tab=pd.read_csv(D/'paired.csv').query('group=="MW"').set_index('pair')
right.set_title('两库宏 F1 相对 LS10 的变化（百分点）',fontsize=11,pad=8)
right.axvline(0,ls='--',lw=1,color='#8399aa')
right.set_ylim(3.5,-.5)
right.set_yticks([])
right.grid(axis='x',color='#ebeff1')
right.set_axisbelow(True)
right.text(0,0,'基准',ha='center',va='center',bbox=dict(fc='white',ec='none',pad=1))
for i,arm in enumerate(['Group','Coarse','P6'],1):
    r=tab.loc[arm+'-LS10']
    right.hlines(i,r.lo,r.hi,lw=2,color='#157369')
    right.scatter(r.F1,i,s=40,color='#157369',zorder=3)
    right.text(r.F1,i-.17,f'{r.F1:+.3f}',ha='center',va='bottom',color='#125d56',weight='bold')
for ax in (left,right):
    ax.tick_params(length=0,pad=7)
    for sp in ax.spines.values():sp.set_visible(False)
fig.text(.026,.043,'MotionSense 24 人、WISDM 48 人  /  六颗种子  /  同一三轴 CNN  /  横线为固定模型的按人配对重抽 95% 区间',size=10,color='#49657b')
fig.savefig(D/'directions.png',dpi=130)
