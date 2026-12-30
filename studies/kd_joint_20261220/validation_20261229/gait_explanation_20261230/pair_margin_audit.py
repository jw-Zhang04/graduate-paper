"""Source-only pairwise diagnostic on held people of existing models. No model fitting or use of h0."""
from pathlib import Path
from itertools import combinations
import numpy as np,pandas as pd,hashlib
H=Path(__file__).resolve().parent
P=H.parent/'parallel_20261230'/'risk_suppression_pilot'/'runs'
LABEL={'AICOS':['walk','run','up','down','sit','stand'],'MOT':['down','up','walk','run','stand','sit'],'WISDM':['walk','run','stairs','sit','stand']}
G={'walk','up','down','stairs'}
ARMS=('LS10','P3','P6','Suppress6')
rec=[];hashes=[]
def auc(a,b):
 b=np.sort(b);return (np.searchsorted(b,a,side='left')+np.searchsorted(b,a,side='right')).mean()/(2*len(b))
for ds,l in LABEL.items():
 pairs=list(combinations([x for x in ('walk','up','down','stairs') if x in l],2))
 # negative comparison (walk vs run) to quantify how specific gait ambiguity is.
 pairs.append(('walk','run'))
 for h in (1,2,3):
  for seed in (38101,38102):
   for arm in ARMS:
    p=P/f'{ds}_{h}_{seed}_{arm}.npz';hashes.append((p.name,hashlib.sha256(p.read_bytes()).hexdigest()))
    with np.load(p,allow_pickle=False) as d:
     y,who,z,idx=d['y'],d['subject'],d['logits'].astype(float),d['query_row']
    for an,bn in pairs:
     a,b=l.index(an),l.index(bn);s=z[:,a]-z[:,b]
     persons=np.unique(who)
     assert len(persons)>=2
     assert np.all([np.any((y==a)&(who==i)) and np.any((y==b)&(who==i)) for i in persons])
     for i in persons:
      ma=(y==a)&(who==i);mb=(y==b)&(who==i)
      aa=s[ma];bb=s[mb]
      # Ties follow numpy's argmax index rule.
      pair_correct_a=(aa>0)|((aa==0)&(a<b));pair_correct_b=(bb<0)|((bb==0)&(b<a))
      za=z[ma].argmax(1);zb=z[mb].argmax(1)
      cross1=np.mean([auc(aa,s[(y==b)&(who==j)]) for j in persons if j!=i])
      cross2=np.mean([auc(s[(y==a)&(who==j)],bb) for j in persons if j!=i])
      # Balanced rates measured on paired class candidates; no deployment oracle.
      pacc=.5*(pair_correct_a.mean()+pair_correct_b.mean());facc=.5*((za==a).mean()+(zb==b).mean())
      pairlost=.5*((pair_correct_a&(za!=a)).mean()+(pair_correct_b&(zb!=b)).mean())
      assert abs(pacc-facc-pairlost)<1e-10
      # gap of per-person score medians (not classification accuracy).
      rec.append(dict(ds=ds,h=h,seed=seed,arm=arm,person=int(i),pair=an+'|'+bn,within_auc=auc(aa,bb),cross_auc=.5*(cross1+cross2),pair_acc=pacc,full_acc=facc,other_competition=pairlost,margin_center=.5*(np.median(aa)+np.median(bb)),median_separation=np.median(aa)-np.median(bb),a_lose_pair=1-pair_correct_a.mean(),b_lose_pair=1-pair_correct_b.mean()))
df=pd.DataFrame(rec);df.to_csv(H/'pair_person.csv',index=False)
metrics=['within_auc','cross_auc','pair_acc','full_acc','other_competition','a_lose_pair','b_lose_pair']
df['auc_gap']=df.within_auc-df.cross_auc
metrics+=['auc_gap']
mean=df.groupby(['ds','pair','arm'])[metrics].mean().reset_index()
mean.to_csv(H/'pair_summary.csv',index=False)
res=[]
for (ds,pair,arm),g in df.groupby(['ds','pair','arm']):
 z=g.groupby('person')[metrics].mean().to_numpy();rng=np.random.default_rng(20261230)
 boot=z[rng.integers(0,len(z),(10000,len(z)))].mean(1)
 for k,m in enumerate(metrics):res.append(dict(ds=ds,pair=pair,arm=arm,metric=m,mean=z[:,k].mean(),lo=np.quantile(boot[:,k],.025),hi=np.quantile(boot[:,k],.975)))
pd.DataFrame(res).to_csv(H/'pair_intervals.csv',index=False)
pd.DataFrame(sorted(set(hashes)),columns=['input','sha256']).to_csv(H/'pair_inputs_sha256.csv',index=False)
print((mean[mean.arm=='P3'].set_index(['ds','pair','arm'])*100).to_string(float_format=lambda x:f'{x:.2f}'))

