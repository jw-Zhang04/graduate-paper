"""Matched completed-cell-only scoring. No tuning. Distinguish incomplete from full scope."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import hashlib,itertools,json,sys
import numpy as np,pandas as pd
from scipy.special import logsumexp
D=Path(__file__).resolve().parent
ARMS=('P3','M6','S6','Qhalf');DS=('AICOS','MOT','WISDM');SEEDS=(25101,25102);LANES=('T12_V3','T13_V2','T23_V1')
PAIRS=(('Qhalf','S6'),('Qhalf','M6'),('Qhalf','P3'),('S6','M6'),('S6','P3'),('M6','P3'))
MET=['F1_pp','acc_pp','macro_recall_pp','top2_pp','NLL','Brier','pair_NLL','other_NLL']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def met(z,y):
 z=z.astype(float);ls=z-logsumexp(z,axis=1,keepdims=True);p=np.exp(ls);K=z.shape[1];oh=np.eye(K)[y]
 yp=z.argmax(1);top2=np.argpartition(z,-2,axis=1)[:,-2:]
 rival=np.where(oh.astype(bool),-np.inf,z).max(1);pair=np.logaddexp(0,rival-z[np.arange(len(y)),y]);nll=-ls[np.arange(len(y)),y]
 return dict(pred=yp,ok=yp==y,top2=(top2==y[:,None]).any(1),nll=nll,brier=((p-oh)**2).sum(1),pair=pair,rest=nll-pair)
def f1rec(y,p,k):
 c=np.bincount(k*y+p,minlength=k*k).reshape(k,k)
 assert (c.sum(1)>0).all()
 return 200*(c.diagonal()/(c.sum(1)+c.sum(0))).mean(),100*(c.diagonal()/c.sum(1)).mean(),c
def cell_data(d,l,s):
 ep=D/'endpoints'/f'{d}_{l}_s{s}'
 if not (ep/'COMPLETE.json').is_file():return None
 h=json.loads((ep/'COMPLETE.json').read_text());rc=json.loads((ep/'design.json').read_text())
 assert h['models']==4 and h['updates']==4800 and h['logits_sha256']==sha(ep/'validation_logits.npz') and h['target_pack_sha256']==sha(ep/'train_targets.npz')
 e=pd.read_csv(ep/'query_original_windows.csv');t=pd.read_csv(ep/'train_original_windows.csv')
 assert set(t.fold)==set(map(int,l[1:3])) and set(e.fold)=={int(l[-1])} and set(e.person).isdisjoint(t.person) and e.manifest_row.is_unique
 K=e.y.nunique();assert e.groupby('person').y.nunique().eq(K).all()
 assert rc['train_people']==sorted(set(t.person)) and rc['query_people']==sorted(set(e.person))
 with np.load(ep/'validation_logits.npz',allow_pickle=False) as zz:
  for col,n in [('original_window_id','manifest_row'),('y','y'),('person','person')]:np.testing.assert_array_equal(zz[col],e[n])
  z={a:zz[a].copy() for a in ARMS}
 for a in ARMS:
  ar=json.loads((ep/(a+'.json')).read_text())
  assert ar['logits_sha256']==sha(ep/(a+'.npy')) and ar['pt_sha256']==sha(ep/(a+'.pt')) and ar['replay_bit_equal'] and ar['steps']==1200
  assert z[a].shape==(len(e),K) and np.isfinite(z[a]).all()
  np.testing.assert_array_equal(z[a],np.load(ep/(a+'.npy'),allow_pickle=False))
 return e,z
def bootstrap(v,scope,draws=10000):
 # v is dataset x person mean over paired seeds, each person appears exactly once per dataset.
 rng=np.random.default_rng(20261230)
 boot=np.zeros(draws);gs=list(v.groupby('ds',sort=True))
 for _,g in gs:
  x=g[scope].to_numpy();boot+=x[rng.integers(len(x),size=(draws,len(x)))].mean(1)/len(gs)
 return np.quantile(boot,[.025,.975]).tolist()
def main():
 dat={};missing=[]
 for d,l,s in itertools.product(DS,LANES,SEEDS):
  de=cell_data(d,l,s)
  if de is not None:dat[d,l,s]=de
  else:missing.append([d,l,s])
 if not dat:raise SystemExit('No matched cells complete')
 A=[];R=[];F=[];C=[];seen=set()
 for (d,l,s),(e,z) in dat.items():
  Y=e.y.to_numpy();u=e.person.to_numpy();K=Y.max()+1
  assert not any((d,s,int(p)) in seen for p in np.unique(u))
  seen.update((d,s,int(p)) for p in np.unique(u))
  a={n:met(z[n],Y) for n in ARMS}
  for hh in np.unique(u):
   ix=np.flatnonzero(u==hh);y=Y[ix];n=len(ix);rows={}
   base=dict(ds=d,lane=l,seed=s,person=hh,windows=n)
   for arm,v in a.items():
    f,rec,conf=f1rec(y,v['pred'][ix],K)
    m=dict(zip(MET,[f,100*v['ok'][ix].mean(),rec,100*v['top2'][ix].mean(),v['nll'][ix].mean(),v['brier'][ix].mean(),v['pair'][ix].mean(),v['rest'][ix].mean()]))
    rows[arm]=m;A.append(dict(**base,arm=arm,**m))
    for j,k in itertools.product(range(K),repeat=2):C.append(dict(**base,arm=arm,true=j,pred=k,count=conf[j,k]))
   for x,yarm in PAIRS:
    v,b=a[x],a[yarm];diff={m:rows[x][m]-rows[yarm][m] for m in MET}
    pair=x+'-'+yarm;R.append(dict(**base,pair=pair,**diff))
    nll=v['nll'][ix]-b['nll'][ix];now=v['ok'][ix];old=b['ok'][ix]
    pieces=[('corrected',now&~old),('damaged',~now&old),('both_correct',now&old),('both_wrong',~now&~old)]
    assert abs(sum(nll[g].sum()/n for _,g in pieces)-diff['NLL'])<1e-12
    for c,g in pieces:F.append(dict(**base,pair=pair,cell=c,count=int(g.sum()),share=float(g.mean()),signed_NLL=float(nll[g].sum()/n)))
 A,R,F,C=map(pd.DataFrame,[A,R,F,C])
 # Use a separate immutable scoring snapshot name per completed cell coverage; allow re-run to corroborate no changes.
 name='results_full' if not missing else f'results_partial_{len(dat):02d}_cells'
 out=D/name;out.mkdir(exist_ok=True)
 H=R.groupby(['ds','pair','person'],as_index=False)[MET].mean()
 Hd=H.groupby(['ds','pair'],as_index=False)[MET].mean();Hs=R.groupby(['ds','pair','seed'],as_index=False)[MET].mean()
 Hp=A.groupby(['ds','person','arm'],as_index=False)[MET].mean()
 absolute=Hp.groupby(['ds','arm'],as_index=False)[MET].mean()
 folds=R.groupby(['ds','pair','lane'],as_index=False)[MET].mean()
 # Equal library aggregation after participant means; incomplete scopes are explicitly labelled.
 result=[]
 for pair,v in H.groupby('pair'):
  for m in MET:
   means=v.groupby('ds')[m].mean();lo,hi=bootstrap(v,m)
   result.append(dict(pair=pair,metric=m,mean_equal_library=means.mean(),lo=lo,hi=hi,libraries=len(means),people=len(v),people_positive=int((v[m]>0).sum()),people_negative=int((v[m]<0).sum()),positive_libraries=int((means>0).sum()),completed_cells=len(dat),missing_cells=len(missing),complete=(not missing)))
 FF=F.groupby(['ds','pair','person','cell'],as_index=False)[['share','signed_NLL']].mean()
 FG=FF.groupby(['ds','pair','cell'],as_index=False)[['share','signed_NLL']].mean()
 np.testing.assert_allclose(FG.groupby(['ds','pair']).signed_NLL.sum(),Hd.set_index(['ds','pair']).NLL,rtol=0,atol=1e-12)
 summary=pd.DataFrame(result)
 for t,f in [(A,'absolute_person_seed'),(R,'paired_person_seed'),(F,'four_cells_person_seed'),(C,'confusion_person_seed'),(H,'paired_person_avg'),(Hd,'paired_by_dataset'),(Hs,'paired_by_seed'),(folds,'paired_by_lane'),(absolute,'absolute_by_dataset'),(FG,'four_cells_dataset'),(summary,'equal_library_contrasts')]:t.to_csv(out/(f+'.csv'),index=False,float_format='%.12g')
 scope=dict(complete=not missing,completed_cells=[list(k) for k in dat],missing_cells=missing,fits=len(dat)*len(ARMS),updates=len(dat)*4800,unique_people=R[['ds','person']].drop_duplicates().groupby('ds').size().to_dict(),unique_window_count={d:int(sum(len(e) for l in LANES for e in [next((a for (dd,ll,ss),(a,z) in dat.items() if dd==d and ll==l),[])])) for d in DS},bootstrap='10000 paired subject draws within dataset, conditional on fitted model and seed coverage; no multiplicity adjustment',score_tables='comprehensive source-only paired completed-cell results',scope='pilot only; no candidate tuning')
 (out/'scope.json').write_text(json.dumps(scope,indent=2))
 print(json.dumps(scope),flush=True)
 print(summary[summary.metric.isin(['F1_pp','NLL'])].to_string(index=False),flush=True)
if __name__=='__main__':main()
