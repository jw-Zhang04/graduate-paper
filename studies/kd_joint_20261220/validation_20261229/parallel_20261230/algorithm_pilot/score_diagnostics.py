"""Supplementary prespecified read-only scorer. Refuses incomplete 144 endpoint matrix."""
from pathlib import Path
import hashlib,json,numpy as np,pandas as pd
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent
RUN=HERE/'runs';SEEDS=(37101,37102)
DATASETS=('AICOS','MOT','WISDM')
ARMS=('LS10','P3','P6','Match3','Match6','Shuffle3','Shuffle6','StudentOnly')
spec=[(ds,h,seed,arm) for ds in DATASETS for h in (1,2,3) for seed in SEEDS for arm in ARMS]
assert all((RUN/f'{ds}_{h}_{seed}_{a}.npz').is_file() and (RUN/f'{ds}_{h}_{seed}_{a}.pt').is_file() for ds,h,seed,a in spec), 'require 144 completed artifacts'
rows=[];qa=[]
for ds in DATASETS:
 for h in (1,2,3):
  for seed in SEEDS:
   p=RUN/f'{ds}_{h}_{seed}_recipe.npz'
   with np.load(p,allow_pickle=False) as d:
    doses=d['doses'];n=doses[:,3];groups=len(n);qa0=json.loads(str(d['qa']))
    qrow=dict(ds=ds,h=h,seed=seed,groups=groups,single_rival=float(np.mean(doses[:,4]==1)),zero_dose_group=float(np.mean(doses[:,1]*doses[:,2]<=1e-12)),student_nonzero_teacher_zero_rival_group=float(np.mean((doses[:,1]*doses[:,2]>1e-12)&(doses[:,4]==1))),student_unmatchable_weight=float(np.sum(n[(doses[:,1]*doses[:,2]>1e-12)&(doses[:,4]==1)])/n.sum()),fixed_shuffle=float(np.sum(doses[:,5])/n.sum()))
    for a,v in qa0.items():qa.append(dict(**qrow,arm=a,**v))
    assert abs(qa0['Match3']['rms']-qa0['Match6']['rms'])<1e-10
   z={};y=None
   for a in ARMS:
    path=RUN/f'{ds}_{h}_{seed}_{a}'
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as d:
     assert hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest()==str(d['weight_sha256'])
     assert str(d['target_sha256'])==qa0[a]['target_sha256']
     if y is None:y=d['y'];person=d['subject'];query=d['query_row']
     else:np.testing.assert_array_equal(y,d['y']);np.testing.assert_array_equal(person,d['subject']);np.testing.assert_array_equal(query,d['query_row'])
     z[a]=d['logits'].astype(float)
   ii=np.arange(len(y));ref=z['P3'].copy();ref[ii,y]=-np.inf;r=ref.argmax(1)
   L={}
   for a,v in z.items():
    logp=v-np.logaddexp.reduce(v,axis=1)[:,None];prob=np.exp(logp);pred=v.argmax(1);win=(v[ii,y]>v[ii,r])|((v[ii,y]==v[ii,r])&(y<r));correct=pred==y
    l2=np.logaddexp(0,v[ii,r]-v[ii,y]);nll=-logp[ii,y]
    wrong=v.copy();wrong[ii,y]=-np.inf
    L[a]=dict(pred=pred,correct=correct,win=win,nll=nll,nll2=l2,nll_other=nll-l2,brier=np.sum((prob-np.eye(z[a].shape[1])[y])**2,axis=1),margin=v[ii,y]-v[ii,r],new_rival=wrong.argmax(1)!=r)
   comparisons=[('Match6','P3'),('Match6','Shuffle6'),('Match3','Shuffle3'),('Match6','Match3'),('Match6','P6'),('Match6','LS10'),('Match6','StudentOnly'),('P6','P3'),('StudentOnly','P3')]
   for a,b in comparisons:
    A,B=L[a],L[b]
    for pid in np.unique(person):
     j=person==pid;v=dict(ds=ds,h=h,seed=seed,contrast=a+'-'+b,person=int(pid))
     v['f1']=100*(f1_score(y[j],A['pred'][j],average='macro',zero_division=0)-f1_score(y[j],B['pred'][j],average='macro',zero_division=0))
     v.update(acc=100*np.mean(A['correct'][j].astype(float)-B['correct'][j]),corrected=100*np.mean(A['correct'][j]&~B['correct'][j]),damaged=100*np.mean(~A['correct'][j]&B['correct'][j]),binary=100*np.mean(A['win'][j].astype(float)-B['win'][j]),o_state=100*np.mean((A['win'][j]&~A['correct'][j]).astype(float)-(B['win'][j]&~B['correct'][j])),same_prediction_error=100*np.mean((A['pred'][j]==B['pred'][j])&~A['correct'][j]&~B['correct'][j]),new_rival=100*np.mean(A['new_rival'][j].astype(float)-B['new_rival'][j]))
     for key in ['nll','nll2','nll_other','brier','margin']:v[key]=np.mean(A[key][j]-B[key][j])
     rows.append(v)
Q=pd.DataFrame(qa);Q.to_csv(HERE/'target_audit.csv',index=False)
D=pd.DataFrame(rows);idx=['ds','h','seed','person'];metrics=[x for x in D.columns if x not in idx+['contrast']]
a=D.query("contrast=='Match6-Shuffle6'").set_index(idx)[metrics];b=D.query("contrast=='Match3-Shuffle3'").set_index(idx)[metrics];assert a.index.equals(b.index)
# Only signed linear contrasts receive a difference-in-difference; transition rates not linear comparisons.
lin=['f1','acc','binary','o_state','new_rival','nll','nll2','nll_other','brier','margin']
D=pd.concat([D,(a[lin]-b[lin]).reset_index().assign(contrast='axis_alignment_interaction')],ignore_index=True)
D.to_csv(HERE/'paired_diagnostics_person.csv',index=False)
out=[]
for contrast,g in D.groupby('contrast'):
 p=g.groupby(['ds','person'])[metrics].mean()
 for key in metrics:
  if p[key].isna().all():continue
  B=[];m=[];kw={}
  for j,(ds,v) in enumerate(p.groupby('ds')):
   x=v[key].to_numpy();rng=np.random.default_rng(37110+j)
   B.append(x[rng.integers(0,len(x),(10000,len(x)))].mean(1));m.append(x.mean());kw[ds]=x.mean()
  b=np.mean(B,axis=0);out.append(dict(contrast=contrast,metric=key,mean=np.mean(m),lo=np.quantile(b,.025),hi=np.quantile(b,.975),lo97_5=np.quantile(b,.0125),hi97_5=np.quantile(b,.9875),**kw))
pd.DataFrame(out).to_csv(HERE/'paired_diagnostics.csv',index=False)
print('DIAGNOSTICS_COMPLETE',len(Q),len(D),len(out))
