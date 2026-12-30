"""Phase 2: score already frozen pairs without refitting or selecting model endpoints."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import hashlib,io,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from pair import D,S,L,sh
A=['P3','P6','M3','M6','S3','S6','LS10']
CON={'P6-P3':{'P6':1,'P3':-1},'M6-M3':{'M6':1,'M3':-1},'S6-S3':{'S6':1,'S3':-1},'M6-P6':{'M6':1,'P6':-1},'M3-P3':{'M3':1,'P3':-1},'S6-M6':{'S6':1,'M6':-1},'S3-M3':{'S3':1,'M3':-1},'axis_allocation_interaction':{'S6':1,'M6':-1,'S3':-1,'M3':1},'axis_mass_interaction':{'M6':1,'P6':-1,'M3':-1,'P3':1}}
CON.update({a+'-LS10':{a:1,'LS10':-1} for a in A[:-1]})
MET=['rank','split','reverse','both','end_i','end_j','pred_flip','sign_flip']
def verify():
 p=D/'frozen_pairs';r=json.loads((p/'RECEIPT.json').read_text())
 assert not r['predictions_read'] and r['protocol_sha256']==sh(D/'PROTOCOL.md') and r['pair_code_sha256']==sh(D/'pair.py')
 for k,v in r['files'].items():assert sh(p/k)==v
 return pd.read_csv(p/'pair_ledger.csv.gz').reset_index(names='pairid')
def logits(ds,fold,seed,e):
 chap='07_pms_supervision' if ds in ('MOT','KU') else '17_pms_remaining_libraries'
 path=D.parent/('HAR07_full.zip' if ds in ('MOT','KU') else 'HAR17_full.zip');lane='T'+''.join(str(k) for k in [1,2,3] if k!=fold)+'_V'+str(fold)
 p=f'{chap}/endpoints/{ds}_{lane}_s{seed}/';v=e[e.fold==fold]
 with zipfile.ZipFile(path) as z:
  md=pd.read_csv(io.BytesIO(z.read(f'{chap}/metadata/{ds}_V{fold}_query.csv')))
  for x,y in [('person','person'),('y','y'),('manifest_row','native_eval_row'),('paired_row','paired_row'),('fold','source_fold')]:np.testing.assert_array_equal(v[x],md[y])
  if 'source_eval_row' in md:np.testing.assert_array_equal(v.index,md.source_eval_row)
  r=json.loads(z.read(p+'COMPLETE.json'));buf=z.read(p+'all_source_validation_logits.npz')
  assert r['logits_pack_sha256']==hashlib.sha256(buf).hexdigest() and r['models']==7 and r['saved_reload_bit_equal_all']
  with np.load(io.BytesIO(buf),allow_pickle=False) as h:
   print('PACK KEYS',list(h.files)) if ds=='MOT' and fold==1 and seed==24101 else None
   zz={a:h[a] for a in A}
  for a in A:
   raw=z.read(p+a+'.npy');receipt=json.loads(z.read(p+a+'.json'));assert receipt['logits_sha256']==hashlib.sha256(raw).hexdigest() and receipt['save_reload_bit_equal']
   np.testing.assert_array_equal(zz[a],np.load(io.BytesIO(raw),allow_pickle=False));assert zz[a].shape==(len(v),len(L[ds])) and np.isfinite(zz[a]).all()
 return zz,v
def pscore(p,z,ind):
 i=ind.get_indexer(p.i);j=ind.get_indexer(p.j);a=p.a.to_numpy();b=p.b.to_numpy();assert min(i.min(),j.min())>=0
 zi=z[i].astype(float);zj=z[j].astype(float);u=np.arange(len(i));m=zi[u,a]-zi[u,b];n=zj[u,a]-zj[u,b]
 y_i=p.y_i.to_numpy();y_j=p.y_j.to_numpy();pr_i=zi.argmax(1);pr_j=zj.argmax(1)
 return dict(rank=(m>n).astype(float)+.5*(m==n),split=(m>0)&(n<0),reverse=(m<0)&(n>0),both=(pr_i==y_i)&(pr_j==y_j),end_i=pr_i==y_i,end_j=pr_j==y_j,pred_flip=pr_i!=pr_j,sign_flip=(m*n)<0,margin_i=m,margin_j=n,multiclass_pred_i=pr_i,multiclass_pred_j=pr_j)
def summarize(v,out):
 keys=['ds','person','classpair','scope','seed','arm']
 H=v.groupby(keys,as_index=False)[MET].mean()
 h=H.groupby(keys[:-2]+['arm'],as_index=False)[MET].mean()
 x=h.pivot(index=['ds','person','classpair','scope'],columns='arm',values=MET)
 diff=[]
 for name,weights in CON.items():
  d=sum(x.xs(a,axis=1,level='arm')*w for a,w in weights.items()).reset_index();d['contrast']=name;diff.append(d)
 R=pd.concat(diff,ignore_index=True);R.to_csv(out/'person_classpair_contrasts.csv.gz',index=False,float_format='%.12g')
 H.to_csv(out/'absolute_person_seed.csv.gz',index=False)
 h.groupby(['ds','classpair','scope','arm'],as_index=False)[MET].mean().to_csv(out/'absolute_by_dataset_classpair.csv',index=False)
 # all classpair results (person counts) and classpair-averaged person results.
 S=R.groupby(['ds','person','scope','contrast'],as_index=False)[MET].mean()
 C=R.groupby(['ds','classpair','scope','contrast'],as_index=False)[MET].mean();C.to_csv(out/'classpair_contrasts.csv',index=False)
 S.to_csv(out/'person_contrasts.csv.gz',index=False)
 # Bootstrap at person level, conditional on fixed models; use joint draws across metrics.
 def boot(t):
  means=t[MET].to_numpy();rng=np.random.default_rng(20261230)
  b=means[rng.integers(len(t),size=(5000,len(t)))].mean(1);return b.mean(0),b
 rows=[]
 for (scope,pair),q in S.groupby(['scope','contrast']):
  B=[];levels=[]
  for ds,g in q.groupby('ds'):
   _,b=boot(g);y=g[MET].to_numpy().mean(0)
   if ds!='KU':B.append(b);levels.append(y)
   for k,m in enumerate(MET):rows.append(dict(scope=scope,contrast=pair,dataset=ds,metric=m,n_people=len(g),mean=y[k],lo=np.quantile(b[:,k],.025),hi=np.quantile(b[:,k],.975)))
  assert B
  b=np.mean(B,axis=0);mv=np.mean(levels,axis=0)
  for k,m in enumerate(MET):rows.append(dict(scope=scope,contrast=pair,dataset='main_equal',metric=m,n_people=len(q[q.ds!='KU']),mean=mv[k],lo=np.quantile(b[:,k],.025),hi=np.quantile(b[:,k],.975)))
 pd.DataFrame(rows).to_csv(out/'bootstrap.csv',index=False)
 # seed-direction agreement on each real pair; two model seeds never considered independent participants.
 K=v.pivot_table(index=['pairid','ds','person','classpair','scope','arm'],columns='seed',values=['rank','split','both'],aggfunc='first')
 rows=[]
 for m in ['rank','split','both']:
  a,b=K[m][24101],K[m][24102]
  r=K.reset_index()[['pairid','ds','person','classpair','scope','arm']].copy();r.columns=[x[0] if isinstance(x,tuple) else x for x in r.columns];r['metric']=m;r['agree']=(a==b).to_numpy();r['both_win']=((a==1)&(b==1)).to_numpy();r['both_lose']=((a==0)&(b==0)).to_numpy();rows.append(r)
 U=pd.concat(rows,ignore_index=True);U.groupby(['ds','person','classpair','scope','arm','metric'],as_index=False)[['agree','both_win','both_lose']].mean().to_csv(out/'seed_agreement_person.csv.gz',index=False)
 # same-window comparative change direction across seeds for all contrasts, not just absolute classification agreement.
 V=v.pivot_table(index=['pairid','ds','person','classpair','scope','seed'],columns='arm',values=['rank','split','both'],aggfunc='first')
 rr=[]
 for contrast,weights in CON.items():
  x=sum(V.xs(a,axis=1,level='arm')*w for a,w in weights.items()).reset_index()
  for metric in ['rank','split','both']:
   q=x.pivot(index=['pairid','ds','person','classpair','scope'],columns='seed',values=metric)
   a,b=np.sign(q[24101]),np.sign(q[24102]);t=q.reset_index().drop(columns=[24101,24102]);t['contrast']=contrast;t['metric']=metric;t['both_positive']=((a>0)&(b>0)).to_numpy();t['both_negative']=((a<0)&(b<0)).to_numpy();t['reversal']=(a*b<0).to_numpy();t['one_or_both_zero']=((a*b)==0).to_numpy();rr.append(t.groupby(['ds','person','classpair','scope','contrast','metric'],as_index=False)[['both_positive','both_negative','reversal','one_or_both_zero']].mean())
 pd.concat(rr).to_csv(out/'seed_contrast_agreement_person.csv.gz',index=False)
def gyro(v,out):
 # Within fixed person × classpair × close/far nearest-pair strata. Contrast uses mean two seed differences at identical pair.
 u=v[(v.scope=='near')&v.gyro_high.notna()&v.ds.isin(['MOT','AICOS'])]
 w=u.pivot_table(index=['pairid','ds','person','classpair','close','gyro_high','seed'],columns='arm',values=['rank','split','both'],aggfunc='first')
 spec=CON['axis_allocation_interaction'];d=sum(w.xs(a,axis=1,level='arm')*k for a,k in spec.items()).groupby(level=['pairid','ds','person','classpair','close','gyro_high']).mean().reset_index()
 allr=[];perm=[]
 for ds,tt in d.groupby('ds'):
  rng=np.random.default_rng(20261230);rr=[];pr=[];pe=[]
  for (p,cp,cl),g in tt.groupby(['person','classpair','close']):
   a=g[['rank','split','both']].to_numpy();hi=g.gyro_high.to_numpy(dtype=bool);nh=hi.sum();nl=(~hi).sum()
   if not nh or not nl:continue
   m=a[hi].mean(0)-a[~hi].mean(0);r=np.empty((2000,3))
   for ix in range(2000):
    pp=rng.permutation(len(hi));r[ix]=a[pp[:nh]].mean(0)-a[pp[nh:]].mean(0)
   rr.append(dict(ds=ds,person=p,classpair=cp,close=cl,high_pairs=int(nh),low_pairs=int(nl),rank=m[0],split=m[1],both=m[2]));pr.append(r);pe.append(p)
  if rr:
   df=pd.DataFrame(rr);allr.append(df);unique=sorted(set(pe));b=np.mean([np.mean([r for r,p in zip(pr,pe) if p==x],axis=0) for x in unique],axis=0);true=df.groupby('person')[['rank','split','both']].mean().mean()
   for k,m in enumerate(['rank','split','both']):
    perm.append(dict(ds=ds,metric=m,eligible_people=len(unique),eligible_strata=len(rr),mean_high_minus_low=true[m],null_lo=np.quantile(b[:,k],.025),null_hi=np.quantile(b[:,k],.975),two_sided_randomization=(1+(abs(b[:,k])>=abs(true[m])).sum())/2001))
 pd.concat(allr).to_csv(out/'gyro_interaction_person_stratum.csv',index=False);pd.DataFrame(perm).to_csv(out/'gyro_permutation.csv',index=False)
def main():
 p=verify();out=D/'results';out.mkdir(exist_ok=False);frames=[];source=[]
 for ds in L:
  e=pd.read_csv(S/f'{ds}_eval_source_rows.csv.gz')
  for fold in [1,2,3]:
   q=p[(p.ds==ds)&(p.fold==fold)];assert len(q)
   np.testing.assert_array_equal(e.iloc[q.i].manifest_row,q.id_i);np.testing.assert_array_equal(e.iloc[q.j].manifest_row,q.id_j)
   for seed in [24101,24102]:
    Z,ind=logits(ds,fold,seed,e)
    for arm,z in Z.items():
     r=q.assign(seed=seed,arm=arm,**pscore(q,z,ind.index));r['scope']=r['mode'];frames.append(r)
   print('SCORED',ds,fold,flush=True)
 v=pd.concat(frames,ignore_index=True);assert len(v)==len(p)*14
 # raw score ledger no repeated close rows.
 col=['pairid','ds','person','classpair','seed','arm','mode','close','gyro_high']+MET+['margin_i','margin_j','multiclass_pred_i','multiclass_pred_j'];v[col].to_csv(out/'pair_scores.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
 close=v[(v.scope=='near')&v.close].copy().assign(scope='near_close');far=v[(v.scope=='near')&~v.close].copy().assign(scope='near_notclose');v=pd.concat([v,close,far],ignore_index=True)
 summarize(v,out);gyro(v,out)
 (out/'SCOPE.json').write_text(json.dumps(dict(original_pairs=len(p),models=168,scored_pair_arm_seed_rows=len(p)*14,inputs='archive 07/17 verified terminal logits; no model training',fixed_pair_sha256=sh(D/'frozen_pairs/pair_ledger.csv.gz'),source_only=True,gyro_strata='only MOT/AICOS'),indent=2));print('SCORE_COMPLETE',len(p),flush=True)
if __name__=='__main__':main()
