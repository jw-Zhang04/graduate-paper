"""Nested-source OOF half-cap cycle capacity. No new held validation predictions."""
from pathlib import Path
from itertools import combinations
import numpy as np,pandas as pd,hashlib,json
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'algorithm_pilot'/'runs'
assert SRC.exists(),SRC
rows=[]; source=set();count=0;maxerr=0.
for ds in ('AICOS','MOT','WISDM'):
 for h in (1,2,3):
  o=SRC/f'{ds}_{h}_oof.npz'
  source.add(o)
  with np.load(o,allow_pickle=False) as d:
   a,b,s,rows0=d['teacher3'],d['teacher6'],d['student'],d['train_row']
  assert np.all((a==0).sum(1)==1) and np.all((b==0).sum(1)==1)
  y=a.argmin(1);np.testing.assert_array_equal(y,b.argmin(1))
  k=a.shape[-1];B=.1*(1-1/k)
  ss=s.copy();ss[np.arange(len(y)),y]=-np.inf;r0=ss.argmax(1)
  for seed in (37101,37102):
   p=SRC/f'{ds}_{h}_{seed}_recipe.npz';source.add(p)
   with np.load(p,allow_pickle=False) as d:
    np.testing.assert_array_equal(d['train_row'],rows0)
    ii,g,w,r,R=d['ii'],d['gid'],d['w'],d['rival'],d['R3']
   yy=y[ii];np.testing.assert_array_equal(r,r0[ii]); assert np.all(r!=yy)
   for scope,gid in [('person_action',g),('class',yy)]:
    ccols=[]
    for group in np.unique(gid):
     j=gid==group; assert np.unique(yy[j]).size==1
     y0=yy[j][0]; ww=w[j];rr=r[j]
     cap=.5*B*R[y0,rr]*ww
     c=np.bincount(rr,cap,minlength=k)
     # For exchange cycles, each edge quantity consumes the same weighted cap on both ends.
     # Max total consumed across vertices = min(sum c, 2*(sum c-max c)).
     v=min(c.sum(),2*(c.sum()-c.max()))
     E=list(combinations(range(k),2)); M=np.zeros((k,len(E)))
     for l,(e1,e2) in enumerate(E):M[e1,l]=M[e2,l]=1
     if count<100 or count%31==0:
      sol=linprog(-2*np.ones(len(E)),A_ub=M,b_ub=c,bounds=(0,None),method='highs')
      assert sol.success
      maxerr=max(maxerr,abs(-sol.fun-v));assert abs(-sol.fun-v)<1e-9
     count+=1
     ccols.append(dict(ds=ds,h=h,seed=seed,scope=scope,group=int(group),y=int(y0),n=int(j.sum()),w=ww.sum(),rival_support=int(np.count_nonzero(c>0)),half_cap=c.sum(),capacity=v,zero_capacity=v<1e-12,baseline_danger=2*c.sum()))
    rows.extend(ccols)
df=pd.DataFrame(rows);df.to_csv(HERE/'groups.csv',index=False)
s=df.groupby(['ds','h','seed','scope']).agg(w=('w','sum'),capacity=('capacity','sum'),half_cap=('half_cap','sum'),baseline_danger=('baseline_danger','sum'),zero_fraction=('zero_capacity','mean')).reset_index()
s['mean_max_delta']=s.capacity/s.w
s['max_relative_reduction']=s.capacity/s.baseline_danger
s['fraction_of_half_cap']=s.capacity/s.half_cap
s.to_csv(HERE/'fold_capacity.csv',index=False)
summary=s.groupby(['ds','scope'])[['mean_max_delta','max_relative_reduction','fraction_of_half_cap','zero_fraction']].mean().reset_index()
summary.to_csv(HERE/'summary.csv',index=False)
pd.DataFrame([(p.name,hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(source)],columns=['source','sha256']).to_csv(HERE/'sha256.csv',index=False)
(HERE/'receipt.json').write_text(json.dumps({'source_members':len(source),'groups':len(df),'lp_max_abs_error':maxerr,'source_only':True,'half_cap':.5,'old_sampling_seeds':[37101,37102]},indent=2))
print(summary.to_string(index=False,float_format=lambda z:f'{z:.6f}'));print('LP error',maxerr)

