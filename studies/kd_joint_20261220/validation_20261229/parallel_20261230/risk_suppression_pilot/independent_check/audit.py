"""Independent endpoint audit, locked before all 144 endpoints completed. No model fitting."""
from pathlib import Path
import csv,json,hashlib,numpy as np,pandas as pd
from scipy.special import logsumexp
H=Path(__file__).resolve().parent; R=H.parent/'runs'
DS=('AICOS','MOT','WISDM'); S=(38101,38102)
A=('LS10','P3','P6','Suppress3','Suppress6','Shuffle3','Shuffle6','StudentOnlyNeg')
spec=[(ds,h,s,a) for ds in DS for h in (1,2,3) for s in S for a in A]
assert all((R/f'{ds}_{h}_{s}_{a}.npz').is_file() and (R/f'{ds}_{h}_{s}_{a}.pt').is_file() for ds,h,s,a in spec),'incomplete'
def f1(y,p,k):
 c=np.bincount(y*k+p,minlength=k*k).reshape(k,k)
 assert np.all(c.sum(1)>0)
 return 100*np.mean(2*c.diagonal()/(c.sum(0)+c.sum(1)))
def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]; source=[]; checks=[]; count=0; labels={}
for ds in DS:
 for h in (1,2,3):
  for s in S:
   q=H.parent/'recipes'/f'{ds}_{h}_{s}.npz'
   with np.load(q,allow_pickle=False) as d:
    qa=json.loads(str(d['info']))['qa']
    assert abs(qa['Suppress3']['rms']-qa['Suppress6']['rms'])<1e-10
    assert abs(qa['Suppress6']['rms']-qa['Shuffle6']['rms'])<1e-10
    # Group-level zero support and actual signed total target delta.
    for a in A:
     v=qa[a]
     checks.append(dict(ds=ds,h=h,seed=s,arm=a,**v))
   source.append((q.name,sha(q)))
   z={}; y=None
   for a in A:
    p=R/f'{ds}_{h}_{s}_{a}.npz';pt=p.with_suffix('.pt')
    with np.load(p,allow_pickle=False) as d:
     assert len(d['loss'])==450 and np.isfinite(d['loss']).all() and np.isfinite(d['logits']).all()
     assert sha(pt)==str(d['weight_sha256'])
     assert qa[a]['target_sha256']==str(d['target_sha256'])
     if y is None:
      y,people,ids=d['y'],d['subject'],d['query_row']
      assert len(np.unique(ids))==len(ids)
      ky=(ds,h)
      if ky in labels:
       for old,new in zip(labels[ky],(y,people,ids)):np.testing.assert_array_equal(old,new)
      else:labels[ky]=(y,people,ids)
     else:
      for old,new in zip((y,people,ids),(d['y'],d['subject'],d['query_row'])):np.testing.assert_array_equal(old,new)
     z[a]=d['logits'].astype(float)
     source.extend([(p.name,sha(p)),(pt.name,sha(pt))])
   k=z['P3'].shape[1];count+=len(y)*len(A)
   # Existing label map from frozen preparation, not inferred from predictions.
   gait={'AICOS':(0,2,3),'MOT':(2,1,0),'WISDM':(0,2)}[ds]
   for person in np.unique(people):
    j=people==person;yy=y[j]; ii=np.arange(j.sum())
    for a in A:
     v=z[a][j];p=v.argmax(1);pr=np.exp(v-logsumexp(v,axis=1,keepdims=True))
     p3=z['P3'][j].argmax(1)
     gait_mask=np.isin(yy,gait)
     rows.append(dict(ds=ds,h=h,seed=s,person=int(person),arm=a,n=int(j.sum()),f1=f1(yy,p,k),
          nll=-np.log(pr[ii,yy]).mean(),brier=((pr-np.eye(k)[yy])**2).sum(1).mean(),
          acc=100*(p==yy).mean(),gait_acc=100*(p[gait_mask]==yy[gait_mask]).mean(),
          gait_wrong_gait=100*np.mean(np.isin(p[gait_mask],gait)&(p[gait_mask]!=yy[gait_mask])),
          corrected=100*np.mean((p==yy)&(p3!=yy)),damaged=100*np.mean((p!=yy)&(p3==yy))))
for ds in DS:
 p=[set(labels[ds,h][1]) for h in (1,2,3)]
 assert not (p[0]&p[1] or p[0]&p[2] or p[1]&p[2])
df=pd.DataFrame(rows);df.to_csv(H/'person_independent.csv',index=False)
pd.DataFrame(checks).to_csv(H/'target_independent.csv',index=False)
metrics=['f1','acc','nll','brier','gait_acc','gait_wrong_gait']
p=df.pivot(index=['ds','person','seed'],columns='arm',values=metrics)
res=[]
contrasts=[('Suppress6','P3'),('Suppress6','Shuffle6'),('Suppress6','Suppress3'),('Suppress6','LS10'),('Suppress6','P6'),('Suppress6','StudentOnlyNeg'),('Suppress3','Shuffle3'),('StudentOnlyNeg','P3'),('StudentOnlyNeg','LS10'),('Shuffle6','P3'),('Suppress3','P3')]
for a,b in contrasts+[('Interaction','')]:
 if a=='Interaction': v=p.xs('Suppress6',axis=1,level=1)-p.xs('Shuffle6',axis=1,level=1)-p.xs('Suppress3',axis=1,level=1)+p.xs('Shuffle3',axis=1,level=1)
 else:v=p.xs(a,axis=1,level=1)-p.xs(b,axis=1,level=1)
 v0=v.groupby(['ds','person']).mean()
 for m in metrics:
  means=[]; draws=[]; sd={}; triv=[]
  rng=np.random.default_rng(553299)
  for ds in DS:
   xx=v0.loc[ds,m].to_numpy(); means.append(xx.mean());sd[ds]=xx.mean()
   draws.append(xx[rng.integers(0,len(xx),(20000,len(xx)))].mean(1))
   xx.sort();t=int(.1*len(xx));triv.append(xx[t:len(xx)-t].mean())
  bs=np.mean(draws,0)
  seedmean=v[m].groupby(['ds','seed']).mean().groupby('seed').mean()
  res.append(dict(contrast=a+'-'+b if b else a,metric=m,mean=np.mean(means),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),
       lo98_33=np.quantile(bs,1/120),hi98_33=np.quantile(bs,119/120),person_positive=int((v0[m]>0).sum()),person_negative=int((v0[m]<0).sum()),
       trimmed10=np.mean(triv),seed1=seedmean.loc[S[0]],seed2=seedmean.loc[S[1]],**sd))
out=pd.DataFrame(res);out.to_csv(H/'contrasts_independent.csv',index=False)
with open(H/'input_sha256.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['member','sha256']);w.writerows(sorted(set(source)))
(H/'receipt.json').write_text(json.dumps(dict(endpoints=144,eval_prediction_rows=count,unique_people=df[['ds','person']].drop_duplicates().shape[0],records=len(df),inputs=len(set(source)),checks='sha model/target, finite, 450 updates, row alignment, unique person folds'),indent=2))
print(out[out.metric=='f1'].to_string(index=False))

