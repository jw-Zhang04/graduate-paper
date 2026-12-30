"""Existing source-only model outcome confusion audit. No new training or h0."""
from pathlib import Path
import io,zipfile,hashlib,numpy as np,pandas as pd
H=Path(__file__).resolve().parent
P=H.parent/'parallel_20261230'/'risk_suppression_pilot'/'runs'
Z=Path(r'C:\Users\ASUS\Downloads\HAR_Intervention_1f00449d.zip')
LABEL={'AICOS':['walk','run','up','down','sit','stand'],'MOT':['down','up','walk','run','stand','sit'],'WISDM':['walk','run','stairs','sit','stand'],'KU':['down','up','walk','run','stand','sit']}
G={'walk','up','down','stairs'}
rows=[];hashes=[]
def add(cohort,ds,h,s,arm,y,person,z):
 k=len(LABEL[ds]);pred=z.argmax(1)
 for who in np.unique(person):
  mask=person==who;yy=y[mask];pp=pred[mask]
  m=np.bincount(yy*k+pp,minlength=k*k).reshape(k,k)
  assert (m.sum(1)>0).all()
  for i in range(k):
   for j in range(k):
    rows.append(dict(cohort=cohort,ds=ds,fold=h,seed=s,arm=arm,person=int(who),true=LABEL[ds][i],pred=LABEL[ds][j],n=int(m[i,j]),n_true=int(m[i].sum()),pct=100*m[i,j]/m[i].sum()))
for ds in ('AICOS','MOT','WISDM'):
 for h in (1,2,3):
  for s in (38101,38102):
   base=None
   for arm in ('LS10','P3','P6','Suppress6'):
    p=P/f'{ds}_{h}_{s}_{arm}.npz';hashes.append((str(p.name),hashlib.sha256(p.read_bytes()).hexdigest()))
    with np.load(p,allow_pickle=False) as a:
     y,person,ids,z=[a[k] for k in ('y','subject','query_row','logits')]
     if base is None:base=(y,person,ids)
     else:
      for v,w in zip(base,(y,person,ids)):np.testing.assert_array_equal(v,w)
     add('strict_negative',ds,h,s,arm,y,person,z)
with zipfile.ZipFile(Z) as zz:
 for ds in LABEL:
  for h in (1,2,3):
   n=f'investigation/results/runs/{ds}_{h}.npz';b=zz.read(n);hashes.append((n,hashlib.sha256(b).hexdigest()))
   with np.load(io.BytesIO(b),allow_pickle=False) as a:y=a['y'];person=a['subject']
   for s in (36101,36102):
    for arm in ('P3','P6'):
     n=f'investigation/results/runs/{ds}_{h}_{s}_{arm}.npz';b=zz.read(n);hashes.append((n,hashlib.sha256(b).hexdigest()))
     with np.load(io.BytesIO(b),allow_pickle=False) as a:add('historical_intervention',ds,h,s,arm,y,person,a['logits'])
df=pd.DataFrame(rows)
df.to_csv(H/'confusion_person.csv',index=False)
g=df.groupby(['cohort','ds','arm','true','pred']).pct.mean().reset_index()
g.sort_values(['cohort','ds','arm','pct'],ascending=[True,True,True,False]).to_csv(H/'confusion_rates.csv',index=False)
g=g[g.true!=g.pred].copy()
g['gait_pair']=g.true.isin(G)&g.pred.isin(G)
s=g.groupby(['cohort','ds','arm']).apply(lambda x:pd.Series({'all_error_rate_sum':x.pct.sum(),'gait_error_share':x.loc[x.gait_pair,'pct'].sum()/x.pct.sum()}),include_groups=False).reset_index()
s.to_csv(H/'gait_error_share.csv',index=False)
print(g.query("arm=='P3'").sort_values('pct',ascending=False).groupby(['cohort','ds']).head(5).sort_values(['cohort','ds','pct'],ascending=[True,True,False])[['cohort','ds','true','pred','pct']].to_string(index=False,float_format=lambda v:f'{v:.3f}'))
print(s[s.arm=='P3'].to_string(index=False,float_format=lambda v:f'{v:.4f}'))
pd.DataFrame(sorted(set(hashes)),columns=['input','sha256']).to_csv(H/'source_sha256.csv',index=False)

