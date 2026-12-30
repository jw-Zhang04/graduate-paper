"""Strict negative rival suppression source-only pilot; stage1 gates all cells before any new training."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREV=HERE.parent/'algorithm_pilot'
sys.path.insert(0,str(PREV))
import pilot as prev
RUN=HERE/'runs';REC=HERE/'recipes'
RUN.mkdir(exist_ok=True);REC.mkdir(exist_ok=True)
DS=('AICOS','MOT','WISDM');SEEDS=(38101,38102);H=(1,2,3)
ARMS=('LS10','P3','P6','Suppress3','Suppress6','Shuffle3','Shuffle6','StudentOnlyNeg')
INT=('Suppress3','Suppress6','Shuffle3','Shuffle6','StudentOnlyNeg')
STEPS=450;BATCH=48
def fhash(p):return prev.sha_file(p)
def ahash(x):return prev.sha_bytes(x)
def meta(ds):
 f=pd.read_csv(ROOT/'mechanism_20261222/projection/boundary/matched/folds.csv')
 t=pd.read_csv(ROOT/'independent_20261222/results/train.csv' if ds=='AICOS' else ROOT/'selection/results'/ds/'train.csv.gz')
 t['row']=np.arange(len(t));t['fold']=t.person.map(f[f.ds==ds].set_index('person').fold)
 assert not t.fold.isna().any()
 return t[t.fold>0].reset_index(drop=True)[['row','person','fold','y']]
def oof(ds,h,t):
 p=PREV/'runs'/f'{ds}_{h}_oof.npz'
 # Prior manifest binds exact earlier source-training cache (not any validation output).
 old=pd.read_csv(PREV/'FINAL_SHA256.csv'); key=f'runs/{p.name}'
 expected=old[old.path==key].iloc[0]
 assert expected.sha256==fhash(p)
 with np.load(p,allow_pickle=False) as a:
  np.testing.assert_array_equal(a['train_row'],t.row);np.testing.assert_array_equal(a['group'],t.fold)
  return tuple(a[k].copy() for k in ('student','teacher3','teacher6'))
def priors(t,q3,q6,k):
 y=t.y.to_numpy();g=t.groupby(['person','y']).ngroup().to_numpy()
 w=1/np.bincount(g)[g]
 R={}
 for a,q in ((3,q3),(6,q6)):
  z=np.eye(k)[y].T@(w[:,None]*q);R[a]=z/z.sum(1,keepdims=True)
 return R
def allocate(ys,r,w,R3,seed,h,k):
 """Weighted transfer capacities, matching only distinct wrong rivals within a true class."""
 B=.1*(1-1/k)
 cap=.5*B*R3[ys,r]*w
 rem=cap.copy(); template=np.zeros((len(ys),k),float);rng=np.random.default_rng([seed,h,99101])
 for y in range(k):
  pools={j:rng.permutation(np.flatnonzero((ys==y)&(r==j))) for j in range(k) if j!=y}
  pos={j:0 for j in pools}
  total={j:float(rem[v].sum()) for j,v in pools.items()}
  while True:
   active=sorted((j for j in pools if total[j]>1e-13),key=lambda j:(-total[j],j))
   if len(active)<2:break
   a,b=active[:2]
   for j in (a,b):
    while pos[j]<len(pools[j]) and rem[pools[j][pos[j]]]<=1e-14:pos[j]+=1
   if pos[a]>=len(pools[a]):total[a]=0;continue
   if pos[b]>=len(pools[b]):total[b]=0;continue
   i,j=pools[a][pos[a]],pools[b][pos[b]]
   d=min(rem[i],rem[j])
   assert d>0 and r[i]==a and r[j]==b and a!=b
   template[i,a]-=d/w[i];template[i,b]+=d/w[i]
   template[j,b]-=d/w[j];template[j,a]+=d/w[j]
   rem[i]-=d;rem[j]-=d;total[a]-=d;total[b]-=d
 return template,cap
def arrange(template,t,ii,ys,r,w,student,q3,q6,seed,h,k):
 # Every group has identical row-wise true class, fixed source OOF rival, and exact presentation weight.
 person=t.person.to_numpy()[ii]
 groups=pd.DataFrame({'person':person,'y':ys,'r':r}).groupby(['person','y','r']).ngroup().to_numpy()
 ids=np.arange(len(ii));dec=-template[ids,r]
 score3=-q3[ii,r];score6=-q6[ii,r];scorestu=student[ii,r]-student[ii,ys]
 perm={a:ids.copy() for a in INT}
 rng=np.random.default_rng([seed,h,99102]);rng3=np.random.default_rng([seed,h,99103]);rng6=np.random.default_rng([seed,h,99106])
 for g in np.unique(groups):
  ix=np.flatnonzero(groups==g)
  assert np.max(abs(w[ix]-w[ix[0]]))<1e-15
  tie=rng.random(len(ix));templates=ix[np.lexsort((tie,-dec[ix]))]
  for name,score in [('Suppress3',score3),('Suppress6',score6),('StudentOnlyNeg',scorestu)]:
   rows=ix[np.lexsort((tie,-score[ix]))]
   perm[name][rows]=templates
  perm['Shuffle3'][rng3.permutation(ix)]=templates
  perm['Shuffle6'][rng6.permutation(ix)]=templates
 for a,v in perm.items():
  assert np.array_equal(np.sort(v),ids) and np.array_equal(groups[v],groups)
 return perm,groups
def build(ds,h,seed,t):
 k=t.y.nunique();B=.1*(1-1/k)
 student,q3,q6=oof(ds,h,t);R=priors(t,q3,q6,k)
 ii,gid,w=prev.sample(t,seed,h);y=t.y.to_numpy();ys=y[ii]
 wrong=student.copy();wrong[np.arange(len(wrong)),y]=-np.inf;r=wrong.argmax(1)[ii]
 template,cap=allocate(ys,r,w,R[3],seed,h,k)
 perm,groups=arrange(template,t,ii,ys,r,w,student,q3,q6,seed,h,k)
 eye=np.eye(k)[ys];base=(1-B)*eye+B*R[3][ys]
 targets={'LS10':.9*eye+.1/k,'P3':base,'P6':(1-B)*eye+B*R[6][ys]}
 for a in INT:targets[a]=base+template[perm[a]]
 qa={};ids=np.arange(len(ys))
 for a,v in targets.items():
  delta=v-base
  rowerr=float(np.max(abs(v.sum(1)-1)));trueerr=float(np.max(abs(v[ids,ys]-(1-B))))
  rowmin=float(v.min());rivalmax=float(delta[ids,r].max());sup=float(np.average(-delta[ids,r],weights=w))
  exposure=float(np.average(delta[ids,r]<-1e-12,weights=w));tv=float(np.average(abs(delta).sum(1)/2,weights=w));rms=float(np.sqrt(np.average(np.sum(delta**2,axis=1),weights=w)))
  cols=max(float(np.max(np.abs(np.sum(delta[ys==y]*w[ys==y,None],axis=0)))) for y in range(k))
  olddrift=max(float(np.max(np.abs(np.average(delta[gid==g],axis=0,weights=w[gid==g])))) for g in np.unique(gid))
  if a in INT:assert rowerr<=1e-10 and trueerr<=1e-10 and rowmin>=-1e-12 and rivalmax<=1e-12 and cols<=1e-10
  qa[a]=dict(rowerr=rowerr,trueerr=trueerr,rowmin=rowmin,rivalmax=rivalmax,suppression=sup,exposure=exposure,tv=tv,rms=rms,weighted_trueclass_colerr=cols,person_action_drift=olddrift,target_sha256=ahash(v),rival_positive=float(np.average(delta[ids,r]>1e-12,weights=w)))
 for key in ('tv','rms','suppression','exposure'):
  a=[qa[x][key] for x in INT];assert max(a)-min(a)<1e-10,(key,a)
 # Exact matching of template multiset and same source-only rival support makes controls equally negative.
 support=qa['Suppress6']['tv']>=.0005 and qa['Suppress6']['exposure']>=.20
 upper=sum(min(float(cap[ys==y].sum()),2*float(cap[ys==y].sum()-max(cap[(ys==y)&(r==v)].sum() for v in range(k)))) for y in range(k))
 info=dict(ds=ds,h=h,seed=seed,gate=bool(support),groups=len(np.unique(groups)),capacity_total=float(cap.sum()),theoretical_upper=float(upper),used_capacity=float(-np.sum(template[ids,r]*w)),ratio_to_upper=float(-np.sum(template[ids,r]*w)/max(upper,1e-20)),fixed3=float(np.average(perm['Shuffle3']==ids,weights=w)),fixed6=float(np.average(perm['Shuffle6']==ids,weights=w)))
 return targets,dict(qa=qa,**info),dict(ii=ii,gid=gid,w=w,rival=r,groups=groups,R3=R[3],R6=R[6],template=template,train_row=t.row.to_numpy(),**{f'perm_{a}':v for a,v in perm.items()})
def preflight():
 rows=[];qrows=[]
 for ds in DS:
  d=meta(ds)
  for h in H:
   t=d[d.fold!=h].reset_index(drop=True);u=d[d.fold==h];assert not set(t.person)&set(u.person);assert set(t.fold)==set(H)-{h}
   for seed in SEEDS:
    Q,info,arr=build(ds,h,seed,t)
    out=REC/f'{ds}_{h}_{seed}.npz'
    if out.exists():raise RuntimeError('preflight already present')
    prev.save_npz(out,**arr,info=json.dumps(info,sort_keys=True))
    rows.append({k:v for k,v in info.items() if k!='qa'})
    qrows.extend(dict(ds=ds,h=h,seed=seed,arm=a,**v) for a,v in info['qa'].items())
    print('CHECK',ds,h,seed,info['gate'],info['qa']['Suppress6']['tv'],info['qa']['Suppress6']['exposure'],flush=True)
 p=pd.DataFrame(rows);p.to_csv(HERE/'preflight_cells.csv',index=False);pd.DataFrame(qrows).to_csv(HERE/'preflight_target_audit.csv',index=False)
 assert len(p)==18
 print('GATE',int(p.gate.sum()),18,flush=True)
 if p.gate.all():
  # Freeze actual source-only assignment templates before any model fit.
  paths=sorted(REC.glob('*.npz'))
  pd.DataFrame([dict(file=x.name,sha256=fhash(x),bytes=x.stat().st_size) for x in paths]).to_csv(HERE/'RECIPE_SHA256.csv',index=False)
  (HERE/'PREFLIGHT_PASS').write_text('18 of 18 cells passed all frozen constraints; 144 training endpoints authorized\n')
def load_target(ds,h,seed,t):
 p=REC/f'{ds}_{h}_{seed}.npz';rec=pd.read_csv(HERE/'RECIPE_SHA256.csv');assert fhash(p)==rec.loc[rec.file==p.name,'sha256'].iloc[0]
 with np.load(p,allow_pickle=False) as a:
  np.testing.assert_array_equal(a['train_row'],t.row)
  ii,gid,w=(a[key].copy() for key in ('ii','gid','w'))
  k=t.y.nunique();B=.1*(1-1/k);ys=t.y.to_numpy()[ii];eye=np.eye(k)[ys];base=(1-B)*eye+B*a['R3'][ys]
  out={'LS10':.9*eye+.1/k,'P3':base,'P6':(1-B)*eye+B*a['R6'][ys]}
  for z in INT:out[z]=base+a['template'][a[f'perm_{z}']]
  info=json.loads(str(a['info']))
 for z,q in out.items():assert ahash(q)==info['qa'][z]['target_sha256']
 return ii,gid,w,out,info
def train():
 assert (HERE/'PREFLIGHT_PASS').is_file()
 assert pd.read_csv(HERE/'preflight_cells.csv').gate.all()
 print(torch.__version__,torch.cuda.get_device_name(),flush=True)
 for ds in DS:
  d,x=prev.read(ds);raw=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous();raw/=raw.square().mean((1,2),keepdims=True).sqrt()
  q=meta(ds);np.testing.assert_array_equal(q[['row','person','fold','y']],d[['row','person','fold','y']])
  k=d.y.nunique();print('DATA',ds,len(d),d.person.nunique(),flush=True)
  for h in H:
   m=(d.fold!=h).to_numpy();t=d[m].reset_index(drop=True);u=d[~m].reset_index(drop=True)
   for seed in SEEDS:
    ii,gid,w,Q,info=load_target(ds,h,seed,t)
    i2,g2,w2,xb=prev.prepare_stream(raw[m],t,seed,h);np.testing.assert_array_equal(ii,i2);np.testing.assert_array_equal(gid,g2);np.testing.assert_array_equal(w,w2)
    for arm in ARMS:
     base=RUN/f'{ds}_{h}_{seed}_{arm}'
     if prev.exists_complete(base):
      with np.load(base.with_suffix('.npz'),allow_pickle=False) as a:assert str(a['target_sha256'])==info['qa'][arm]['target_sha256']
      continue
     tick=time.time();z,l,st=prev.fit(xb,Q[arm],w,raw[~m],seed,k)
     prev.save_model(base,z,l,st,y=u.y.to_numpy(),subject=u.person.to_numpy(),query_row=u.row.to_numpy(),target_sha256=info['qa'][arm]['target_sha256'])
     print('DONE',ds,h,seed,arm,round(time.time()-tick,1),flush=True)
    del xb
 print('TRAINING_COMPLETE',len(list(RUN.glob('*.pt'))),flush=True)
if __name__=='__main__':
 assert sys.argv[1:] in [['preflight'],['train']]
 if sys.argv[1]=='preflight':preflight()
 else:train()
