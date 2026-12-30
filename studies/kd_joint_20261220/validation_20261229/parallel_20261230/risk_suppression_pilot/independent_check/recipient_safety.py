"""Source OOF alternative recipient safety audit, independent of held-fold outcome."""
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;P=H.parent;PREV=P.parent/'algorithm_pilot'/'runs'
ARM=('Suppress3','Suppress6','Shuffle3','Shuffle6','StudentOnlyNeg')
rows=[]
for p in sorted((P/'recipes').glob('*.npz')):
 ds,h,seed=p.stem.split('_')
 with np.load(PREV/f'{ds}_{h}_oof.npz',allow_pickle=False) as o:
  z=o['student'];y0=o['teacher3'].argmin(1);rows0=o['train_row']
 with np.load(p,allow_pickle=False) as a:
  np.testing.assert_array_equal(a['train_row'],rows0)
  i,w,r,t=(a[key] for key in ('ii','w','rival','template'))
  z=z[i];y=y0[i];j=np.arange(len(i));true=z[j,y];rival=z[j,r]
  wrong=z.copy();wrong[j,y]=-np.inf;wrong[j,r]=-np.inf;second=wrong.argmax(1)
  for arm in ARM:
   d=t[a['perm_'+arm]];gain=np.maximum(d,0)
   total=(w[:,None]*gain).sum();assert total>0
   secondmass=(w*gain[j,second]).sum()
   above=(z>true[:,None]);above[j,y]=False;above[j,r]=False
   already_wrong=(w[:,None]*gain*above).sum()
   near=(rival[:,None]-z)<=.25;near[j,y]=False;near[j,r]=False
   nearmass=(w[:,None]*gain*near).sum()
   gmean=(w[:,None]*gain*(rival[:,None]-z)).sum()/total
   # fraction conditional on OOF error: wrong top1; changes of student predictions not simulated.
   em=z.argmax(1)!=y
   etotal=(w[em,None]*gain[em]).sum()
   rows.append(dict(ds=ds,h=int(h),seed=int(seed),arm=arm,second_wrong_mass_share=secondmass/total,other_wrong_above_true_share=already_wrong/total,near_rival_025_share=nearmass/total,avg_rival_recipient_logit_gap=gmean,conditional_wrong_unsafe_share=already_wrong/etotal if etotal>0 else np.nan,all_mass=total/w.sum()))
f=pd.DataFrame(rows);f.to_csv(H/'recipient_safety.csv',index=False)
print(f.groupby(['ds','arm'])[['second_wrong_mass_share','other_wrong_above_true_share','conditional_wrong_unsafe_share','avg_rival_recipient_logit_gap','near_rival_025_share']].mean().to_string(float_format=lambda x:f'{x:.5f}'))

