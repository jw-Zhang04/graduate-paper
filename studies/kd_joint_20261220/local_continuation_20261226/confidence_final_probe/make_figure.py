"""Static figure of fixed-coverage risk and primary paired candidate benefits."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'outputs'
d=pd.read_csv(OUT/'summary.csv');v=pd.read_csv(OUT/'comparisons.csv')
names={'UCI':'UCI HAR','MOT':'MotionSense'}
colors={'LS10':'#555555','OAID':'#2166ac','AuxPhysics':'#b35806','KD6':'#999999'}
fig,axs=plt.subplots(2,2,figsize=(10.2,6.4),constrained_layout=True,gridspec_kw={'width_ratios':[1.15,1]})
for i,ds in enumerate(('UCI','MOT')):
    ax=axs[i,0];g=d[d.ds==ds].set_index('arm')
    arms=['LS10','KD6','OAID','AuxPhysics'];yy=np.arange(len(arms))
    for j,a in enumerate(arms):
        row=g.loc[a];col=colors[a]
        ax.plot([row.risk80,row.risk100],[j,j],color=col,linewidth=2.2,alpha=.8)
        ax.plot(row.risk80,j,'o',markersize=6,color=col)
        ax.plot(row.risk100,j,'s',markersize=6,mfc='white',mec=col)
        ax.annotate(f'{row.risk80:.2f}',(row.risk80,j),xytext=(-5,-9),textcoords='offset points',ha='right',fontsize=8)
        ax.annotate(f'{row.risk100:.2f}',(row.risk100,j),xytext=(4,-9),textcoords='offset points',ha='left',fontsize=8)
    ax.set_yticks(yy,arms);ax.invert_yaxis();ax.set_xlim(6.5,18);ax.set_ylim(3.5,-.5);ax.set_xlabel('Error rate (%)')
    ax.set_title(names[ds]+' | accepted (●) / all windows (□)')
    ax.grid(axis='x',alpha=.2)
    bx=axs[i,1];bx.axvline(0,color='#777777');bx.axvline(1,color='#b2182b',ls='--')
    for j,a in enumerate(['OAID','AuxPhysics']):
        for shift,metric,marker in [(+.08,'risk80','o'),(-.08,'select_gain','s')]:
            w=v[(v.ds==ds)&(v.arm==a)&(v.control=='LS10')&(v.metric==metric)].iloc[0];mu,lo,hi=w.benefit,w.lo98_75,w.hi98_75
            bx.errorbar(mu,1-j+shift,xerr=[[mu-lo],[hi-mu]],fmt=marker,color=colors[a],mfc=colors[a] if metric=='risk80' else 'white',mew=1.2,capsize=3,markersize=5)
    bx.set_xlim(-.9,1.15);bx.set_ylim(-.5,1.5);bx.set_yticks([1,0],['OAID','AuxPhysics'])
    bx.set_xlabel('Benefit vs LS10 (error-rate points)');bx.set_title(names[ds]+' | primary (●) / extra (□)')
    bx.grid(axis='x',alpha=.2)
fig.suptitle('Fixed 80% within-subject coverage (six seeds; 98.75% paired intervals)',fontsize=12)
fig.savefig(OUT/'confidence.png',dpi=200,bbox_inches='tight')
fig.savefig(OUT/'confidence.svg',bbox_inches='tight')

