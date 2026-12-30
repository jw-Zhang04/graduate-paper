"""Frozen scorer refuses incomplete 144 endpoint matrix. Evaluation reference rival fixed by P3."""
from pathlib import Path
import hashlib,json,numpy as np,pandas as pd
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent
RUN=HERE/'runs';REC=HERE/'recipes';SEEDS=(38101,38102)
DATASETS=('AICOS','MOT','WISDM')
ARMS=('LS10','P3','P6','Suppress3','Suppress6','Shuffle3','Shuffle6','StudentOnlyNeg')
spec=[(ds,h,seed,arm) for ds in DATASETS for h in (1,2,3) for seed in SEEDS for arm in ARMS]
assert all((RUN/f'{ds}_{h}_{seed}_{a}.npz').is_file() and (RUN/f'{ds}_{h}_{seed}_{a}.pt').is_file() for ds,h,seed,a in spec)
assert len(list(RUN.glob('*.pt')))==144
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rsha=pd.read_csv(HERE/'RECIPE_SHA256.csv');rows=[];levels=[]
for ds in DATASETS:
 for h in (1,2,3):
  for seed in SEEDS:
   p=REC/f'{ds}_{h}_{seed}.npz';assert sha(p)==rsha.loc[rsha.file==p.name,'sha256'].iloc[0]
   with np.load(p,allow_pickle=False) as d:info=json.loads(str(d['info']))
   qa=info['qa'];assert info['gate']
   z={};y=None
   for a in ARMS:
    path=RUN/f'{ds}_{h}_{seed}_{a}'
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as d:
     assert sha(path.with_suffix('.pt'))==str(d['weight_sha256'])
     assert str(d['target_sha256'])==qa[a]['target_sha256'] and len(d['loss'])==450 and np.isfinite(d['loss']).all()
     if y is None:y=d['y'];person=d['subject'];query=d['query_row']
     else:np.testing.assert_array_equal(y,d['y']);np.testing.assert_array_equal(person,d['subject']);np.testing.assert_array_equal(query,d['query_row'])
     z[a]=d['logits'].astype(float);assert np.isfinite(z[a]).all()
   ii=np.arange(len(y));ref=z['P3'].copy();ref[ii,y]=-np.inf;r=ref.argmax(1)
   L={}
   for a,v in z.items():
    logp=v-np.logaddexp.reduce(v,axis=1)[:,None];prob=np.exp(logp);pred=v.argmax(1);win=(v[ii,y]>v[ii,r])|((v[ii,y]==v[ii,r])&(y<r));correct=pred==y
    l2=np.logaddexp(0,v[ii,r]-v[ii,y]);nll=-logp[ii,y];wrong=v.copy();wrong[ii,y]=-np.inf
    L[a]=dict(pred=pred,correct=correct,win=win,nll=nll,nll2=l2,nll_other=nll-l2,brier=np.sum((prob-np.eye(z[a].shape[1])[y])**2,axis=1),margin=v[ii,y]-v[ii,r],new_rival=wrong.argmax(1)!=r)
    for pid in np.unique(person):
     j=person==pid;levels.append(dict(ds=ds,h=h,seed=seed,arm=a,person=int(pid),n=int(j.sum()),f1=100*f1_score(y[j],pred[j],average='macro',zero_division=0),acc=100*correct[j].mean(),nll=nll[j].mean(),brier=L[a]['brier'][j].mean()))
   comparisons=[('Suppress6','P3'),('Suppress6','Shuffle6'),('Suppress6','StudentOnlyNeg'),('Suppress3','Shuffle3'),('Suppress6','Suppress3'),('Suppress6','P6'),('Suppress6','LS10'),('Suppress3','P3'),('P6','P3'),('StudentOnlyNeg','P3'),('StudentOnlyNeg','LS10'),('Shuffle6','P3')]
   for a,b in comparisons:
    A,B=L[a],L[b]
    for pid in np.unique(person):
     j=person==pid;v=dict(ds=ds,h=h,seed=seed,contrast=a+'-'+b,person=int(pid))
     v['f1']=100*(f1_score(y[j],A['pred'][j],average='macro',zero_division=0)-f1_score(y[j],B['pred'][j],average='macro',zero_division=0))
     v.update(acc=100*np.mean(A['correct'][j].astype(float)-B['correct'][j]),corrected=100*np.mean(A['correct'][j]&~B['correct'][j]),damaged=100*np.mean(~A['correct'][j]&B['correct'][j]),binary=100*np.mean(A['win'][j].astype(float)-B['win'][j]),o_state=100*np.mean((A['win'][j]&~A['correct'][j]).astype(float)-(B['win'][j]&~B['correct'][j])),same_prediction_error=100*np.mean((A['pred'][j]==B['pred'][j])&~A['correct'][j]&~B['correct'][j]),new_rival=100*np.mean(A['new_rival'][j].astype(float)-B['new_rival'][j]))
     for key in ['nll','nll2','nll_other','brier','margin']:v[key]=np.mean(A[key][j]-B[key][j])
     rows.append(v)
F=pd.DataFrame(levels);assert len(F)==1120;F.to_csv(HERE/'person_scores.csv',index=False)
F.groupby(['ds','arm'])[['f1','acc','nll','brier']].mean().to_csv(HERE/'levels.csv')
D=pd.DataFrame(rows);idx=['ds','h','seed','person'];metrics=[x for x in D.columns if x not in idx+['contrast']]
a=D.query("contrast=='Suppress6-Shuffle6'").set_index(idx)[metrics];b=D.query("contrast=='Suppress3-Shuffle3'").set_index(idx)[metrics];assert a.index.equals(b.index)
# signed linear quantities only for interaction, not correction/damage transition rates.
lin=['f1','acc','binary','o_state','new_rival','nll','nll2','nll_other','brier','margin']
D=pd.concat([D,(a[lin]-b[lin]).reset_index().assign(contrast='axis_alignment_interaction')],ignore_index=True)
D.to_csv(HERE/'paired_diagnostics_person.csv',index=False)
out=[]
for contrast,g in D.groupby('contrast'):
 p=g.groupby(['ds','person'])[metrics].mean()
 for key in metrics:
  if p[key].isna().all():continue
  B=[];means=[];kw={}
  for j,(ds,v) in enumerate(p.groupby('ds')):
   x=v[key].to_numpy();rng=np.random.default_rng(38110+j)
   B.append(x[rng.integers(0,len(x),(10000,len(x)))].mean(1));means.append(x.mean());kw[ds]=x.mean()
  b=np.mean(B,axis=0);z=p[key].to_numpy()
  out.append(dict(contrast=contrast,metric=key,mean=np.mean(means),lo=np.quantile(b,.025),hi=np.quantile(b,.975),lo98_333=np.quantile(b,.05/6),hi98_333=np.quantile(b,1-.05/6),pos=int((z>1e-10).sum()),ties=int((abs(z)<=1e-10).sum()),neg=int((z< -1e-10).sum()),**kw))
pd.DataFrame(out).to_csv(HERE/'paired_diagnostics.csv',index=False)
D.groupby(['ds','seed','contrast'])[metrics].mean().reset_index().to_csv(HERE/'seed_contrasts.csv',index=False)
print('DIAGNOSTICS_COMPLETE',len(F),len(D),len(out))
