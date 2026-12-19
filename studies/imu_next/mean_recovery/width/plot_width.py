"""Draw estimates and individual accuracy differences on separate scales."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
t = pd.read_csv(root/'tests.csv')
p = pd.read_csv(root/'people.csv')
ink, muted = '#193143', '#465f71'
plt.rcParams.update({'font.family':'Microsoft YaHei', 'font.size':11,
                     'text.color':ink, 'xtick.color':muted, 'ytick.color':ink})
fig,(left,right) = plt.subplots(1,2,figsize=(12.4,4.3))
fig.subplots_adjust(left=.185,right=.90,top=.8,bottom=.23,wspace=.28)
for ax,title,lim,ticks in [(left,'A    宏 F1 点差与 95% 同时区间',(-5,1),range(-5,2)),
                           (right,'B    个人窗准确率差（百分点）',(-16,16),[-15,-10,-5,0,5,10,15])]:
    ax.set(xlim=lim,xticks=list(ticks),ylim=(-.57,3.98),yticks=[])
    ax.set_title(title,loc='left',weight='bold',fontsize=13,pad=15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='x',color='#e4e9ee',lw=.7)
    ax.axvline(0,color=muted,lw=1,ls='--')
    ax.axhline(1.7,color='#d5dce2',lw=.8)
right.text(1.04,1.07,'负值人数',transform=right.transAxes,weight='bold',fontsize=10)
for row,y in zip(t.itertuples(),[3.4,2.4,1,0]):
    color = '#086b73' if row.group=='phone' else '#a34c21'
    label = ('手机' if row.group=='phone' else 'USC-HAD')+('    扩窗 H' if row.contrast=='wide' else '    扩窗 H 减原位 H')
    left.text(-5.24,y,label,va='center',ha='right',color=color)
    left.plot([row.joint_lo,row.joint_hi],[y,y],color=color,lw=2.4,solid_capstyle='round')
    left.scatter(row.estimate,y,s=55,color=color,zorder=4)
    left.text(row.estimate,y+.19,f'{row.estimate:.2f}',ha='center',weight='bold',color=color)
    vals=p[(p.dataset==row.group)&(p.view==row.contrast)].H.to_numpy()
    # Deterministic offsets separate nearby points without changing their x values.
    bins=np.rint(vals/.7)
    for v in np.unique(bins):
        x=np.sort(vals[bins==v])
        offset=(np.arange(len(x))-(len(x)-1)/2)*min(.14,.74/len(x))
        right.scatter(x, y+offset,s=23,color=np.where(x<0,color,'#929da8'),edgecolor='white',lw=.4,zorder=3)
    right.text(17.4,y,f'{(vals<0).sum()} / {len(vals)}',va='center',weight='bold',color=color)
fig.text(.5,.048,'H = RMS 的同源增益 − 去均值的同源增益。负值表示去均值获益更多，或该优势在扩窗后扩大。每点代表一名参与者（右图）。',ha='center',fontsize=10,color=muted)
fig.savefig(root/'width.png',dpi=160)
