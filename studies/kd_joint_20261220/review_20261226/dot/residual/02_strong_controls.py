import sys, os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
from zipfile import ZipFile
from itertools import combinations
import pandas as pd, numpy as np, json, time
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
threadpool_limits(1)
R=Path('studies/kd_joint_20261220').resolve(); sys.path.insert(0,str(R/'selection'))
import cohorts
from inputs import teacher_features
def load(ds):
 d=pd.read_csv(R/'selection/results'/ds/'train.csv.gz'); e=pd.read_csv(R/'selection/results'/ds/'evaluation.csv.gz')
 if ds=='KU':
  dd,raw,_=cohorts.ku_windows(True)
  pd.testing.assert_frame_equal(dd,d)
  assert np.array_equal(e.paired_row,np.arange(len(d)))
  return d,raw,np.ones(len(d),bool),d.file.astype(str).values,d.window.values
 acts=['dws','ups','wlk','jog','std','sit']; n=len(d); raw=np.empty((n,100,6),dtype=np.float32)
 with ZipFile('data/MotionSense_A_DeviceMotion.zip') as z:
  for (p,y,t),g in d.groupby(['person','y','trial']):
   a=pd.read_csv(z.open(f'A_DeviceMotion_data/{acts[y]}_{t}/sub_{p}.csv')); u=a[[f'userAcceleration.{c}' for c in 'xyz']].to_numpy()
   gr=a[[f'gravity.{c}' for c in 'xyz']].to_numpy()
   gy=a[[f'rotationRate.{c}' for c in 'xyz']].to_numpy()
   v=np.c_[gr+u,gy]
   for i,k in zip(g.index,g.start): raw[i]=v[k:k+100]
 keep=d.view.eq('other').values
 assert np.array_equal(e.paired_row,np.flatnonzero(keep))
 return d,raw,keep,(d.person.astype(str)+'/'+d.trial.astype(str)).values,d.start.values//100
def fpersons(p,y,a):
 return np.array([100*f1_score(y[p==i],a[p==i],labels=np.arange(6),average='macro',zero_division=0) for i in np.unique(p)])
def probs(q): return np.clip(q,1e-9,None)/np.clip(q,1e-9,None).sum(1,keepdims=True)
def entropy(x): return -(x*np.log(np.clip(x,1e-12,None))).sum(1)/np.log(x.shape[1])
def prev(s,g,step):
 out=np.full(len(s),np.nan)
 for key in np.unique(g):
  ix=np.flatnonzero(g==key); order=np.argsort(step[ix]); ix=ix[order]; good=np.diff(step[ix])==1
  out[ix[1:][good]]=s[ix[:-1][good]]
 return out
def forest():return ExtraTreesClassifier(n_estimators=128,min_samples_leaf=5,criterion='entropy',max_features=8,class_weight='balanced',random_state=7201,n_jobs=1)
def gate():return ExtraTreesRegressor(n_estimators=96,min_samples_leaf=35,max_features=.8,max_depth=6,random_state=7121,n_jobs=1)
def meta_train(x,y,w):
 return make_pipeline(StandardScaler(),Ridge(alpha=.04*w.sum())).fit(x,y,ridge__sample_weight=w)
def calc(ds):
 d,raw,keep,record,step=load(ds); t0=time.monotonic();y=d.y.to_numpy();p=d.person.to_numpy();f=d.fold.to_numpy()
 origin=np.flatnonzero(keep);assert not d.duplicated(['person','file','window'] if ds=='KU' else ['person','y','trial','start']).any()
 if ds=='KU':
  for name,sub in d.groupby('file'):
   ix=np.flatnonzero(d.file==name); np.testing.assert_array_equal(np.diff(d.start_ns.values[ix]),np.diff(step[ix])*2_000_000_000)
 x=teacher_features(raw).astype(float);logamp=np.log(np.sqrt(np.mean(raw[:,:,:3]**2,axis=(1,2))))
 A=np.c_[x[:,:32],logamp];F=np.c_[x,logamp];pred={}
 # triple exclusion produces strictly held-person inner residuals; only triples' A teacher is required.
 for l in [1,2,3]:
  for cut in combinations(range(4),l):
   tr=~np.isin(f,cut);ix=~tr;pr3=forest().fit(A[tr],y[tr]).predict_proba(A[ix]);pr6=forest().fit(F[tr],y[tr]).predict_proba(F[ix]) if l<3 else None
   pred[cut]=(pr3,pr6)
 def lookup(cut,ix):
  cut=tuple(sorted(cut));loc=np.flatnonzero(np.isin(f,cut));i=np.searchsorted(loc,ix);assert np.array_equal(loc[i],ix)
  return [a[i] if a is not None else None for a in pred[cut]]
 def views(q,ii):return np.c_[A[ii],q,entropy(q)]
 def weights(ix):
  counts=pd.Series(p[ix]).value_counts();w=np.array([1/counts[i] for i in p[ix]]);return w*len(w)/w.sum()
 def smooth_base(qfit,fit,qtest,test):
  target=.9*np.eye(6)[y[fit]]+.1/6
  pred0=meta_train(views(qfit,fit),target-qfit,weights(fit)).predict(views(qtest,test))
  return probs(qtest+.5*pred0)
 allout={k:np.full(len(d),np.nan) for k in ['base','six','gain','ent','cls','gainT','entT','clsT']}
 for h in range(4):
  tr=np.flatnonzero(f!=h);te=np.flatnonzero(f==h);q3=np.zeros((len(d),6));q6=q3.copy();lstr=q3.copy()
  q3[te],q6[te]=lookup((h,),te)
  for j in range(4):
   if j==h:continue
   ix=np.flatnonzero(f==j);q3[ix],q6[ix]=lookup((h,j),ix);ids=np.flatnonzero(~np.isin(f,(h,j)));qq=np.zeros_like(q3)
   for v in range(4):
    if v in (h,j):continue
    vx=np.flatnonzero(f==v);qq[vx]=lookup((h,j,v),vx)[0]
   lstr[ix]=smooth_base(qq[ids],ids,q3[ix],ix)
  lstr[te]=smooth_base(q3[tr],tr,q3[te],te)
  V=np.c_[A,lstr,entropy(lstr)];gtarget=(q6.argmax(1)==y).astype(float)-(lstr.argmax(1)==y).astype(float); w=weights(tr)
  G=gate().fit(V[tr],gtarget[tr],sample_weight=w)
  score=G.predict(V[te]);u=entropy(lstr[te]);cl=lstr.argmax(1)
  cs=np.array([np.average(gtarget[tr][cl[tr]==i],weights=w[cl[tr]==i]) if np.any(cl[tr]==i) else np.average(gtarget[tr],weights=w) for i in range(6)])
  gcv=np.zeros(len(tr))
  for j in range(4):
   sub=f[tr]==j
   if not sub.any():continue
   gcv[sub]=gate().fit(V[tr][~sub],gtarget[tr][~sub],sample_weight=w[~sub]).predict(V[tr][sub])
  for k,z in [('base',cl[te]),('six',q6[te].argmax(1)),('gain',prev(score,record[te],step[te])),('ent',prev(u,record[te],step[te])),('cls',prev(cs[cl[te]],record[te],step[te])),('gainT',np.quantile(gcv,.75)),('entT',np.quantile(entropy(lstr[tr]),.75)),('clsT',np.quantile(cs[cl[tr]],.75))]:
   allout[k][te]=z
  print('fold detail',ds,h,'n train/testPeople',len(tr),len(np.unique(p[tr])),len(np.unique(p[te])),'threshold gain/ent/class',round(allout['gainT'][te][0],5),round(allout['entT'][te][0],5),round(allout['clsT'][te][0],5),flush=True)
 p=p[keep];y=y[keep];f=f[keep];g=record[keep];s=step[keep];o={k:v[keep] for k,v in allout.items()}
 # require known scored previous consecutive record; not cross-record or missing-window lookback.
 valid=np.isfinite(prev(np.ones(len(p)),g,s))
 for k in ('gain','ent','cls'):o[k][~valid]=np.nan
 a=o['base'].astype(int);b=o['six'].astype(int);base=fpersons(p,y,a);ff=fpersons(p,y,b); rng=np.random.default_rng(920)
 q={};nn={}
 for k in ('gain','ent','cls'):
  q[k]=np.zeros(len(p),bool)
  for person in np.unique(p):
   ix=np.flatnonzero((p==person)&valid);cnt=int(.25*np.sum(p==person)); assert cnt<=len(ix)
   # tie breaking label-free. Quota is offline equal-budget audit; operating point not used to claim online effectiveness.
   order=np.lexsort((rng.random(len(ix)),-o[k][ix]));q[k][ix[order[:cnt]]]=1
  q[k+'T']=o[k]>=o[k+'T']
 # Ex-ante one decision within each contiguous four-slot block, triggered by previous-window score exceeding training threshold, otherwise mandatory fourth. Incomplete tail excluded for block stress test only.
 blocks=[]
 for name in np.unique(g):
  idx=np.flatnonzero((g==name)&valid);idx=idx[np.argsort(s[idx])]
  for run in np.split(idx,np.flatnonzero(np.diff(s[idx])!=1)+1):
   if len(run)>=4: blocks.extend(run[:4*(len(run)//4)].reshape(-1,4).tolist())
 blocks=np.array(blocks);bm=np.zeros(len(p),bool);bm[blocks.ravel()]=1
 for k in ('gain','ent','cls'):
  ixq=o[k][blocks]>=o[k+'T'][blocks];chosen=np.where(ixq.any(1),ixq.argmax(1),3)
  q[k+'B']=np.zeros(len(p),bool);q[k+'B'][blocks[np.arange(len(blocks)),chosen]]=1
 def stats(k,scope):
  pred=np.where(q[k],b,a);sc=fpersons(p[scope],y[scope],pred[scope]); fix=np.sum(scope&q[k]&(b==y)&(a!=y));harm=np.sum(scope&q[k]&(b!=y)&(a==y))
  nn[k]=sc
  print('STATS',ds,k,int(np.sum(q[k]&scope)),len(p[scope]),sc.mean(),fix,harm,'fold', [round(fpersons(p[scope&(f==j)],y[scope&(f==j)],pred[scope&(f==j)]).mean(),3) for j in range(4)],flush=True)
 for k in list(q.keys()):stats(k,bm if k.endswith('B') else np.ones(len(p),bool))
 people=np.unique(p);print('ANCHORS',ds,len(y),len(people),'eligible',valid.sum(),'all-A',base.mean(),'all-F',ff.mean(),'block-A',fpersons(p[bm],y[bm],a[bm]).mean(),'block-F',fpersons(p[bm],y[bm],b[bm]).mean(),flush=True)
 # per-person matched uniform, seed fixed, 200 draws.
 for mode,scope in [('quota',np.ones(len(p),bool)),('block',bm)]:
  randf=[]
  for person in people:
   ii=np.flatnonzero((p==person)&scope);yy=y[ii];aa=a[ii];bb=b[ii];lookup={v:u for u,v in enumerate(ii)};arr=[]
   if mode=='block':pb=blocks[p[blocks[:,0]]==person]; local=np.vectorize(lookup.get)(pb)
   for draw in range(200):
    if mode=='quota':
     elig=np.flatnonzero(valid[ii]);idx=rng.choice(elig,int(.25*len(ii)),replace=False)
    else:idx=local[np.arange(len(local)),rng.integers(0,4,len(local))]
    pr=aa.copy();pr[idx]=bb[idx];cm=np.bincount(6*yy+pr,minlength=36).reshape(6,6);den=cm.sum(0)+cm.sum(1);arr.append(np.mean(np.divide(2*cm.diagonal(),den,out=np.zeros(6,dtype=float),where=den>0))*100)
   randf.append(np.mean(arr))
  randf=np.array(randf);print('RAND',ds,mode,randf.mean(),flush=True)
  suffix='' if mode=='quota' else 'B'
  for tag,z in [('vsRandom',randf),('vsEntropy',nn['ent'+suffix]),('vsClass',nn['cls'+suffix])]:
   dv=nn['gain'+suffix]-z; boot=np.mean(rng.choice(dv,(10000,len(dv)),replace=True),1)
   print('PAIR',ds,mode,tag,'mean and 95% descriptive',dv.mean(),np.quantile(boot,[.025,.975]),'wins',sum(dv>1e-8),flush=True)
 print('SECONDS',ds,time.monotonic()-t0,flush=True)
for ds in ['KU','MOT']: calc(ds)