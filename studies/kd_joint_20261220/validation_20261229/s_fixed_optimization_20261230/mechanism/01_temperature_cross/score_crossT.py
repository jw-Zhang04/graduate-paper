"""Frozen same-fold T swap after training. Usage: python score_crossT.py CORE_ZIP OUTPUT_DIR."""
from pathlib import Path
import numpy as np, pandas as pd, itertools, hashlib, json, io, zipfile, sys
from scipy.special import logsumexp
ZP=Path(sys.argv[1]); OUT=Path(sys.argv[2]); OUT.mkdir(exist_ok=True,parents=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(ZP.read_bytes())=='dd63214e7a02156f1f70d72c1556495205e6725a4c6a4bf8013ec67ad6e0752d'
Z=zipfile.ZipFile(ZP); P='studies/kd_joint_20261220/validation_20261229/'
DS=['AICOS','MOT','WISDM','KU']; SD=[9101,9102,9103,9201,9202,9203]; AR=['SFixed6','SFixed3']
T=pd.read_csv(Z.open(P+'runs/analysis/performance_review/source_temperatures.csv')).query('width==2 and arm in @AR').set_index(['ds','h','arm']).T.T
L=pd.read_csv(Z.open(P+'runs/performance/locks.csv')).query('width==2 and arm in @AR').set_index(['ds','h','arm'])
ref=pd.read_csv(Z.open(P+'runs/analysis/performance_review/scores_person_seed.csv.gz'),compression='gzip').query('width==2 and arm in @AR').set_index(['ds','fold','seed','arm','person'])
assert len(T)==len(L)==32 and T.index.is_unique and L.index.is_unique
errs=[]; rows=[]; manifest=[]; N=0;temps=[]
for ds,h in itertools.product(DS,range(4)):
 t6=float(T.loc[(ds,h,AR[0]),'T']);t3=float(T.loc[(ds,h,AR[1]),'T'])
 assert 0<t6 and 0<t3
 tr={'ds':ds,'fold':h,'T6':t6,'T3':t3}
 for a in AR:
  for key in ['steps','value']: tr[a+'_'+key]=L.loc[(ds,h,a),key]
 tr['both_locks_match']=all(tr['SFixed6_'+key]==tr['SFixed3_'+key] for key in ['value','steps']);temps.append(tr)
 for seed in SD:
  n=P+f'runs/performance/outer/{ds}_{h}_{seed}_w2.npz'; b=Z.read(n);z=np.load(io.BytesIO(b),allow_pickle=False)
  assert tuple(z['meta'][[0,2,3]])==(h,seed,2) and str(z['ds'])==ds
  y,pers=z['y'],z['person']; K=z[AR[0]].shape[1];N+=len(y)
  manifest.append({'ds':ds,'fold':h,'seed':seed,'windows':len(y),'sha':sha(b),'shard':n})
  for a in AR:
   xx=z[a].astype(float); ix=list(z['lock_arms']).index(a)
   assert z['lock_values'][ix]==tr[a+'_value'] and z['lock_steps'][ix]==tr[a+'_steps'] and xx.shape==(len(y),K) and np.isfinite(xx).all()
   for lab,t in [('raw',1.),('T6',t6),('T3',t3)]:
    logits=xx/t; lp=logits-logsumexp(logits,axis=1)[:,None]; prob=np.exp(lp)
    assert np.array_equal(xx.argmax(1),logits.argmax(1))
    nll=-lp[np.arange(len(y)),y]; brier=((prob-np.eye(K)[y])**2).sum(1)
    for p in np.unique(pers):
     g=pers==p; s={'ds':ds,'fold':h,'seed':seed,'person':p,'arm':a,'Tsource':lab,'NLL':nll[g].mean(),'Brier':brier[g].mean(),'windows':g.sum()};rows.append(s)
     if lab=='raw' or lab[-1]==a[-1]:
      postfix='' if lab=='raw' else '_T'; rr=ref.loc[(ds,h,seed,a,p)]; assert rr.windows==g.sum()
      errs.extend(abs(s[key]-rr[key+postfix]) for key in ['NLL','Brier'])
A=pd.DataFrame(rows); TT=pd.DataFrame(temps)
assert N==38267*6 and len(manifest)==96 and len(A)==112*6*6 and max(errs)<1e-6
TT.to_csv(OUT/'temperatures_and_locks.csv',index=False)
pd.DataFrame(manifest).to_csv(OUT/'inputs.csv',index=False)
A.to_csv(OUT/'absolute_person_seed.csv.gz',index=False)
mean=A.groupby(['ds','fold','person','arm','Tsource'])[['NLL','Brier']].mean().reset_index()
abs_ds=mean.groupby(['ds','arm','Tsource'])[['NLL','Brier']].mean().reset_index(); abs_main=abs_ds[abs_ds.ds!='KU'].groupby(['arm','Tsource'])[['NLL','Brier']].mean().reset_index().assign(ds='main_equal')
pd.concat([abs_ds,abs_main],ignore_index=True).to_csv(OUT/'absolute.csv',index=False)
rng=np.random.default_rng(20261230);R=[];C=[];fold=[];rseed=[]
for m in ['NLL','Brier']:
 v=A.pivot(index=['ds','fold','person','seed'],columns=['arm','Tsource'],values=m)
 s6,s3=v.SFixed6,v.SFixed3
 ef=pd.DataFrame({'raw':s6.raw-s3.raw,'common_T6':s6.T6-s3.T6,'common_T3':s6.T3-s3.T3,'own_T':s6.T6-s3.T3,'swap_T':s6.T3-s3.T6,'model_at_common_T_avg':((s6.T6-s3.T6)+(s6.T3-s3.T3))/2,'temperature_at_common_model_avg':((s6.T6-s6.T3)+(s3.T6-s3.T3))/2,'interaction':(s6.T6-s3.T6)-(s6.T3-s3.T3)})
 np.testing.assert_allclose(ef.own_T,ef.model_at_common_T_avg+ef.temperature_at_common_model_avg,rtol=0,atol=1e-12)
 for k in ef.columns:
  C.extend(dict(ds=d,fold=h,person=p,seed=sd,metric=m,contrast=k,delta=dd) for (d,h,p,sd),dd in ef[k].items())
 for (d,h),rr in ef.groupby(level=['ds','fold']):
  for k in ef.columns:fold.append(dict(ds=d,fold=h,metric=m,contrast=k,mean=rr[k].mean()))
 for (d,sd),rr in ef.groupby(level=['ds','seed']):
  for k in ef.columns:rseed.append(dict(ds=d,seed=sd,metric=m,contrast=k,mean=rr[k].mean()))
 ef=ef.groupby(level=['ds','fold','person']).mean()
 for domain in DS+['main_equal']:
  libs=DS[:3] if domain=='main_equal' else [domain]
  obs=ef.loc[libs];boot=0.; est=0.
  for d in libs:
   arr=obs.loc[d].to_numpy();est+=arr.mean(0)/len(libs)
   boot+=arr[rng.integers(0,len(arr),size=(10000,len(arr)))].mean(1)/len(libs)
  ci=np.quantile(boot,[.025,.975],axis=0)
  for j,k in enumerate(ef.columns):
   R.append(dict(scope=domain,metric=m,contrast=k,delta=est[j],lo=ci[0,j],hi=ci[1,j],people_lower=int((obs[k]<0).sum()),n=len(obs)))
pd.DataFrame(C).to_csv(OUT/'contrasts_person_seed.csv.gz',index=False)
pd.DataFrame(fold).to_csv(OUT/'contrast_by_fold.csv',index=False)
pd.DataFrame(rseed).to_csv(OUT/'contrast_by_seed.csv',index=False)
r=pd.DataFrame(R);r.to_csv(OUT/'contrasts.csv',index=False)
(OUT/'audit.json').write_text(json.dumps(dict(source_sha=sha(ZP.read_bytes()),fits=0,temperatures_fit=0,shards=len(manifest),people=112,unique_source_dataset_windows=N//6,seed_window_rows=N,reference_max_error=max(errs),checks=len(errs),scores_equal_argmax=True,aligned_within_same_shard=True,bootstrap='10000 paired people resampled within library, subject-level seed averages, equal library weighting, conditional on realized fits, no correction'),indent=2))
print(r.query("metric=='NLL' and scope in ['main_equal','KU']").to_string(index=False));print(r.query("contrast in ['common_T3','common_T6','raw','own_T']").pivot(index=['scope','metric'],columns='contrast',values='delta').to_string())
