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
 d,raw,keep,record,step=load(ds); t0=time.monotonic(); y=d.y.to_numpy();p=d.person.to_numpy(); f=d.fold.to_numpy()
 x=teacher_features(raw).astype(float); logamp=np.log(np.sqrt(np.mean(raw[:,:,:3]**2,axis=(1,2))))
 A=np.c_[x[:,:32],logamp]; F=np.c_[x,logamp]
 # All arms share the real accel amplitude; the only extra six-axis channel block is angular velocity.
 pred={}
 for cut in list(combinations(range(4),1))+list(combinations(range(4),2)):
  tr=~np.isin(f,cut); ix=~tr
  pred[cut]=tuple(m.fit(Z[tr],y[tr]).predict_proba(Z[ix]) for Z,m in [(A,forest()),(F,forest())])
 # Reconstruct fold-specific nuisance predictions.
 def lookup(cut,ix):
  pos=np.flatnonzero(np.isin(f,cut)); ii=np.searchsorted(pos,ix); assert np.array_equal(pos[ii],ix)
  return [a[ii] for a in pred[cut]]
 out={}
 for name in ('q3','q6','CEres','LSres','KDres','KDres_gate','KDres_shuffle','benefit','unc','g','u','gprior','uprior','fold'): out[name]=np.zeros(len(d),float)
 for h in range(4):
  tr=np.flatnonzero(f!=h); te=np.flatnonzero(f==h); q3=np.zeros((len(d),6));q6=q3.copy()
  q3[te],q6[te]=lookup((h,),te)
  for j in range(4):
   if h==j:continue
   ix=np.flatnonzero(f==j);q3[ix],q6[ix]=lookup(tuple(sorted((h,j))),ix)
  # OOF confidence/direction visible to student, all available from acc.
  V=np.c_[A,q3,entropy(q3)]
  counts=pd.Series(p[tr]).value_counts(); w=np.array([1/counts[i] for i in p[tr]]);w*=len(tr)/w.sum()
  one=np.eye(6)[y]
  dif=q6-q3; labels=np.c_[one[tr]-q3[tr],(.9*one+.1/6)[tr]-q3[tr],dif[tr]]
  rng=np.random.default_rng(8123+h)
  sh=dif[tr].copy()
  for v in np.unique(y[tr]):
   ix=np.flatnonzero(y[tr]==v);sh[ix]=sh[rng.permutation(ix)]
  m=meta_train(V[tr],np.c_[labels,sh],w); est=np.split(m.predict(V[te]),4,axis=1)
  # Predict real-world incremental *correct decisions*, not teacher entropy alone.
  gtarget=(q6.argmax(1)==y).astype(float)-(q3.argmax(1)==y).astype(float)
  G=gate().fit(V[tr],gtarget[tr],sample_weight=w); score=G.predict(V[te])
  # Internal held-person scores calibrate a single operating point: highest quartile.
  cvscores=np.zeros(len(tr))
  for j in range(4):
   mask=f[tr]==j
   if not mask.any():continue
   G2=gate().fit(V[tr][~mask],gtarget[tr][~mask],sample_weight=w[~mask]);cvscores[mask]=G2.predict(V[tr][mask])
  gt=np.quantile(cvscores,.75);ut=np.quantile(entropy(q3[tr]),.75)
  current=np.greater_equal(score,gt); uc=entropy(q3[te])>=ut
  prior=prev(score,record[te],step[te]);unprior=prev(entropy(q3[te]),record[te],step[te])
  out['gprior'][te]=prior>=gt;out['uprior'][te]=unprior>=ut
  out['g'][te]=current;out['u'][te]=uc;out['benefit'][te]=gtarget[te];out['unc'][te]=entropy(q3[te])
  for name,z in zip(['CEres','LSres','KDres','KDres_shuffle'],est):
   out[name][te]=(q3[te]+.5*z).argmax(1)
  out['KDres_gate'][te]=(q3[te]+.5*est[2]*current[:,None]).argmax(1)
  out['q3'][te]=q3[te].argmax(1);out['q6'][te]=q6[te].argmax(1)
  print('fold',ds,h,flush=True)
 y=y[keep];p=p[keep];f=f[keep]; record=record[keep];step=step[keep]
 for k in list(out):out[k]=out[k][keep]
 a=out['q3'];b=out['q6']; rawbenefit=(b==y).astype(float)-(a==y).astype(float)
 mi=fpersons(p,y,a)
 print('BASE',ds,'n people',len(y),len(mi),'q3 q6',mi.mean(),fpersons(p,y,b).mean(),'fixed/broken',sum(rawbenefit==1),sum(rawbenefit==-1),flush=True)
 for k in ('CEres','LSres','KDres','KDres_gate','KDres_shuffle'):
  score=fpersons(p,y,out[k]); print('RES',k,'mean, delta vs q3, n+/-/tie, folds',score.mean(),(score-mi).mean(),np.sum(score-mi>1e-8),np.sum(score-mi< -1e-8),np.sum(abs(score-mi)<=1e-8),[round(np.mean(fpersons(p[f==j],y[f==j],out[k][f==j])-fpersons(p[f==j],y[f==j],a[f==j])),2) for j in range(4)],flush=True)
 for k in ('g','u','gprior','uprior'):
  route=out[k].astype(bool);model=np.where(route,b,a); m=fpersons(p,y,model)
  # Arrival-rate-matched RNG, per person, no class conditioning; first/after-gap cannot be selected for lagged modes.
  eligible=np.isfinite(prev(np.ones(len(y)),record,step)) if 'prior' in k else np.ones(len(y),bool)
  rng=np.random.default_rng(831);nmc=200; randperson=[]; mm=[]
  for person in np.unique(p):
   ix=np.flatnonzero(p==person); cnt=route[ix].sum(); elig=np.flatnonzero(eligible[ix]);assert cnt<=len(elig); yy=y[ix];aa=a[ix];bb=b[ix]
   arr=[]
   for _ in range(nmc):
    rt=rng.choice(elig,cnt,replace=False); pr=aa.copy();pr[rt]=bb[rt]
    cm=np.bincount(6*yy+pr.astype(int),minlength=36).reshape(6,6);den=cm.sum(0)+cm.sum(1);arr.append(np.mean(np.divide(2*cm.diagonal(),den,out=np.zeros(6,dtype=float),where=den>0))*100)
   randperson.append(np.mean(arr))
  rp=np.array(randperson)
  print('ROUTE',k,'coverage, macroF1, vsQ3, vsrandom, wins people, fixes+,breaks-, fold vsQ3',route.mean(),m.mean(),(m-mi).mean(),(m-rp).mean(),(m>rp).sum(),np.sum(route*(rawbenefit==1)),np.sum(route*(rawbenefit==-1)), [round(np.mean(fpersons(p[f==j],y[f==j],model[f==j])-fpersons(p[f==j],y[f==j],a[f==j])),2) for j in range(4)],flush=True)
 print('SECONDS',time.monotonic()-t0,flush=True)
for ds in ['KU','MOT']:calc(ds)