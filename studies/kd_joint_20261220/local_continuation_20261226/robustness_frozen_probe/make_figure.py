"""Frozen condition figure: absolute F1 and predeclared degradation delta."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'outputs'
s=pd.read_csv(OUT/'summary.csv')
c={'LS10':'#333333','OAID':'#2166ac','AuxPhysics':'#b35806'}
m={'LS10':'o','OAID':'s','AuxPhysics':'^'}
dsnames={'UCI':'UCI HAR','MOT':'MotionSense'}
fig,axs=plt.subplots(2,2,figsize=(10.4,6.7),gridspec_kw={'width_ratios':[1,1.3]},constrained_layout=True)
for i,ds in enumerate(('UCI','MOT')):
    ax=axs[i,0]
    g=s[(s.ds==ds)&(s.metric=='macro')]
    for a in ('LS10','OAID','AuxPhysics'):
        t=g[g.arm==a].sort_values('angle');x=[0,20,35];v=[t.clean.iloc[0],*t.rotated.tolist()]
        ax.plot(x,v,marker=m[a],linewidth=1.5,markersize=5,alpha=.82,label=a,color=c[a])
    ax.set_title(dsnames[ds]+' | absolute macro-F1')
    ax.set_xticks([0,20,35]);ax.set_xlabel('Fixed coordinate offset (degrees)');ax.set_ylabel('Macro-F1 (%)')
    ax.grid(axis='y',alpha=.2)
    if i==0:ax.legend(loc='lower left',frameon=False,fontsize=8)
    bx=axs[i,1];bx.axvline(0,color='#666',linewidth=1);bx.axvline(1,color='#b2182b',linewidth=1,linestyle='--')
    order=[('OAID',20),('AuxPhysics',20),('OAID',35),('AuxPhysics',35)]
    yy=np.arange(4)[::-1]
    for y,(a,ang) in zip(yy,order):
        v=g[(g.arm==a)&(g.angle==ang)].iloc[0]
        mu,lo,hi=v.robust_vs_LS_mean,v.robust_vs_LS_lo98_75,v.robust_vs_LS_hi98_75
        bx.errorbar(mu,y,xerr=[[mu-lo],[hi-mu]],fmt=m[a],color=c[a],markersize=5,capsize=3,mfc=c[a] if ang==20 else 'white',mew=1.2,elinewidth=1.5)
    bx.set_yticks(yy,[f'{a} {ang}°'+(' (primary)' if ang==20 else '') for a,ang in order],fontsize=9)
    bx.set_ylim(-.55,3.55);bx.set_xlim(-1.15,1.15);bx.grid(axis='x',alpha=.2)
    bx.set_title(dsnames[ds]+' | reduction in F1 loss vs LS10')
    bx.set_xlabel('Difference-in-degradation (F1 points)')
fig.suptitle('Frozen student robustness: six directions averaged, all six seeds',fontsize=13)
fig.savefig(OUT/'robustness.png',dpi=200,bbox_inches='tight')
fig.savefig(OUT/'robustness.svg',bbox_inches='tight')

