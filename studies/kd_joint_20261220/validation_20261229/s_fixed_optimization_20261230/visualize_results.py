"""Two compact plots from completed source-pilot data, no tuning or reanalysis."""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;R=D/'results_full'
def main():
 assert json.loads((R/'scope.json').read_text())['complete']
 x=pd.read_csv(R/'paired_by_dataset.csv');a=pd.read_csv(R/'equal_library_contrasts.csv');dsets=['AICOS','MOT','WISDM'];cols=['#0072B2','#D55E00','#009E73']
 pairs=['Qhalf-S6','Qhalf-M6','Qhalf-P3']
 fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for ax,field,label in zip(axs,['F1_pp','NLL'],['F1 change (percentage points; higher is better)','Raw NLL change (lower is better)']):
  for i,(d,c) in enumerate(zip(dsets,cols)):
   sub=x[x.ds==d].set_index('pair');ax.scatter([sub.loc[p,field] for p in pairs],np.arange(3)+(i-1)*.12,s=31,c=c,label=d,zorder=3)
  cells=a[a.metric==field].set_index('pair').loc[pairs];means=cells.mean_equal_library.to_numpy()
  ax.errorbar(means,np.arange(3)+.26,xerr=np.array([means-cells.lo,cells.hi-means]),fmt='D',color='black',capsize=3,ms=4,label='Equal-library, 95% participant interval')
  ax.axvline(0,lw=1,color='#777777',ls='--');ax.set_yticks(np.arange(3),['Qhalf vs S6','Qhalf vs M6','Qhalf vs P3']);ax.set_xlabel(label);ax.invert_yaxis();ax.set_ylim(2.6,-.45);ax.grid(axis='x',alpha=.2)
 axs[0].legend(loc='best',fontsize=7); fig.suptitle('25K source-only matched pilot: 3 datasets, 18 paired cells')
 fig.savefig(R/'paired_contrasts.png',dpi=175);plt.close(fig)
if __name__=='__main__':main()
