"""Paper figure draft; nothing is selected from the held data here."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;O=HERE/'outputs'
def main():
 a=pd.read_csv(O/'family_summary.csv');t=pd.read_csv(O/'T1_summary.csv')
 fig,ax=plt.subplots(1,2,figsize=(11.2,5.0))
 fig.subplots_adjust(left=.25,right=.98,bottom=.18,top=.82,wspace=.35)
 families=[('TREE_to_TREE','Tree → tree'),('CNN_to_CNN','CNN → CNN'),('TREE_to_CNN_energy','Tree → CNN (matched RMS)'),('OAID_to_CNN','Original OAID → CNN'),('mimic3_to_CNN','3-axis direct mimic'),('mimic6_to_CNN','6-axis direct mimic')]
 c={'UCI':'#285d93','MOT':'#277864'}
 for ds,dy in [('UCI',.14),('MOT',-.14)]:
  for j,(name,lab) in enumerate(families):
   y=5-j+dy
   w=a[(a.ds==ds)&(a.pair==name)&(a.weight=='class')&(a.component=='within')&(a['style']=='cross')&(a.metric=='gain')].iloc[0]
   v=100*w['mean'];lo=100*w.person_seed_lo;hi=100*w.person_seed_hi
   ax[0].errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',ms=5.5,capsize=2.6,color=c[ds],label=ds if j==0 else '')
 for ds,dy in [('UCI',.14),('MOT',-.14)]:
  for j,(name,lab) in enumerate(families[:3]):
   y=5-j+dy
   w=t[(t.ds==ds)&(t.pair==name)&(t.component=='within')&(t['style']=='cross')&(t.metric=='gain')].iloc[0]
   v=100*w['mean'];lo=100*w.person_seed_lo;hi=100*w.person_seed_hi
   ax[1].errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',ms=5.5,capsize=2.6,color=c[ds])
 for k,x in enumerate(ax):
  x.axvline(0,color='#7d8790',lw=.8);x.axvline(10,color='#aeb5b9',lw=.8,ls='--');x.set_yticks(np.arange(6),labels=[v[1] for v in families[::-1]] if k==0 else ['']*6)
  x.tick_params(axis='y',length=0);x.set_ylim(-.55,5.55);x.grid(axis='x',color='#ecedef')
  for side in ['top','right','left']:x.spines[side].set_visible(False)
  x.set_title(['A  Original matched temperature 2','B  Fixed temperature 1 sensitivity'][k],loc='left',fontsize=12,fontweight='bold')
  x.set_xlabel('Stable within-action error reduction (%)')
  x.set_xlim(-80,100)
 ax[0].legend(loc='lower center',bbox_to_anchor=(1.15,-.29),ncol=2,frameon=False)
 fig.suptitle('Matching the teacher family does not recover its window-level signal',x=.25,y=.96,ha='left',fontsize=15,fontweight='bold')
 for e in ('png','svg'):
  f=O/('teacher_family_diagnostic.'+e);assert not f.exists();fig.savefig(f,dpi=160,bbox_inches='tight',facecolor='white')
if __name__=='__main__':main()
