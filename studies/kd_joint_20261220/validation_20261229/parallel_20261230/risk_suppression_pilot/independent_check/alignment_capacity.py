"""Quantify actual intervention separation, not outcome differences. Source train recipes only."""
from pathlib import Path
import numpy as np,pandas as pd,json
H=Path(__file__).resolve().parent;P=H.parent
C=[('Suppress6','Shuffle6'),('Suppress3','Shuffle3'),('Suppress6','Suppress3'),('Suppress6','StudentOnlyNeg'),('Shuffle3','Shuffle6')]
records=[];groupsout=[]
for p in sorted((P/'recipes').glob('*.npz')):
 ds,h,seed=p.stem.split('_')
 with np.load(p,allow_pickle=False) as a:
  t,w,r,g=(a[x] for x in ('template','w','rival','groups'));i=np.arange(len(r))
  out={k:t[a['perm_'+k]] for k in ('Suppress3','Suppress6','Shuffle3','Shuffle6','StudentOnlyNeg')}
  dec=-t[i,r];m=dec.max()
  # Template pools shared within (person,true class,rival), no scores needed.
  gr=[]
  for j in np.unique(g):
   x=g==j;dv=dec[x]
   gr.append(dict(ds=ds,h=int(h),seed=int(seed),group=int(j),n=x.sum(),w=w[x].sum(),max_dose=dv.max(),min_dose=dv.min(),identical_dose=(dv.max()-dv.min())<1e-12,zero_dose=dv.max()<1e-12))
  groupsout.extend(gr)
  for l,b in C:
   x=out[l]-out[b]
   tv=.5*np.sum(abs(x),axis=1);dr=abs(x[i,r])
   # dr is the direct difference in dangerous decrement; because rows sum to zero, TV>=dr.
   assert np.all(tv+1e-12>=dr)
   ww=w/w.sum()
   records.append(dict(ds=ds,h=int(h),seed=int(seed),contrast=l+'-'+b,TV=ww@tv,danger_dose_absdiff=ww@dr,remaining_TV=ww@(tv-dr),dose_diff_fraction=ww@(dr>1e-12),any_target_diff_fraction=ww@(tv>1e-12),avg_rms=np.sqrt(ww@np.sum(x**2,axis=1)),signed_danger_diff=ww@x[i,r]))
f=pd.DataFrame(records);f.to_csv(H/'alignment_separation.csv',index=False)
g=pd.DataFrame(groupsout);g.to_csv(H/'alignment_group_support.csv',index=False)
print(f.groupby(['ds','contrast'])[['TV','danger_dose_absdiff','remaining_TV','dose_diff_fraction','any_target_diff_fraction','signed_danger_diff']].mean().to_string(float_format=lambda x:f'{x:.6f}'))
print(g.groupby('ds')[['identical_dose','zero_dose']].mean().to_string())

