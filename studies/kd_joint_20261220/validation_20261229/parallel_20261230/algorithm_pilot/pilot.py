"""Frozen source-only student-aware rival residual pilot; restartable, no historical writes."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import torch, numpy as np, pandas as pd
import sys,json,hashlib,time
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REPO=ROOT.parents[1]
assert (ROOT/'base_ce/model.py').exists(),ROOT
os.environ['HAR_REPO']=str(REPO)
sys.path[:0]=[str(ROOT/'base_ce'),str(ROOT/'phase1')]
from model import Student,augment
from inputs import teacher_features
# prepare copied unmodified from previously audited package; call only read(ds), not main/get.
from paired_prepare import read
TORCH_DEVICE='cuda'
STEPS=450;BATCH=48
SEEDS=(37101,37102); OOFSEED=37100
DATASETS=('AICOS','MOT','WISDM')
ARMS=('LS10','P3','P6','Match3','Match6','Shuffle3','Shuffle6','StudentOnly')
assert torch.cuda.is_available()
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
RUN=HERE/'runs';RUN.mkdir(exist_ok=True)
def sha_bytes(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def sha_file(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save_npz(p,**kwargs):
 q=p.with_name(p.name+'.tmp')
 with open(q,'wb') as f:np.savez_compressed(f,**kwargs)
 q.replace(p)
def sample(t,seed,salt):
 rng=np.random.default_rng([seed,salt]);n=STEPS*BATCH
 ii=np.concatenate([rng.permutation(len(t)) for _ in range(1+n//len(t))])[:n]
 gid=t.groupby(['person','y']).ngroup().values[ii];w=1/np.bincount(gid)[gid]
 w*=STEPS/w.sum()
 assert np.all(np.bincount(gid)>0)
 return ii,gid,w
def prepare_stream(x,t,seed,salt):
 ii,gid,w=sample(t,seed,salt)
 torch.manual_seed(seed*10+salt)
 xb=torch.cat([augment(x[i]) for i in np.array_split(ii,30)]).contiguous().to(TORCH_DEVICE)
 return ii,gid,w,xb
def fit(xb,yy,w,ev,seed,classes):
 torch.manual_seed(seed)
 net=Student('motion',classes,width=1).to(TORCH_DEVICE)
 opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0003)
 Y=torch.tensor(yy,dtype=torch.float32,device=TORCH_DEVICE)
 W=torch.tensor(w,dtype=torch.float32,device=TORCH_DEVICE)
 torch.manual_seed(seed+5999)
 curve=[]
 for j in range(STEPS):
  b=slice(j*BATCH,(j+1)*BATCH)
  opt.zero_grad(set_to_none=True)
  loss=-((Y[b]*net(xb[b]).log_softmax(1)).sum(1)*W[b]).sum()
  loss.backward();opt.step();sch.step();curve.append(loss.detach())
 net.eval()
 with torch.inference_mode():z=torch.cat([net(v.to(TORCH_DEVICE)) for v in ev.split(192)]).cpu().numpy()
 l=torch.stack(curve).cpu().numpy();assert np.isfinite(l).all() and np.isfinite(z).all()
 state={k:v.detach().cpu() for k,v in net.state_dict().items()}
 return z,l,state
def save_model(base,z,l,st,**meta):
 p=base.with_suffix('.pt');tmp=p.with_name(p.name+'.tmp')
 torch.save(st,tmp);tmp.replace(p)
 save_npz(base.with_suffix('.npz'),logits=z,loss=l,weight_sha256=sha_file(p),**meta)
def exists_complete(base):
 p=base.with_suffix('.pt');q=base.with_suffix('.npz')
 if not p.exists() or not q.exists():return False
 with np.load(q,allow_pickle=False) as a: assert str(a['weight_sha256'])==sha_file(p) and len(a['loss'])==STEPS and np.isfinite(a['logits']).all()
 return True
def oof(ds,h,t,x,F,k):
 base=RUN/f'{ds}_{h}_oof.npz'
 # Do not consult heldout source validation fold h for any training target.
 if base.exists():
  with np.load(base,allow_pickle=False) as a:
   np.testing.assert_array_equal(a['train_row'],t.row)
   return a['student'],a['teacher3'],a['teacher6']
 student=np.full((len(t),k),np.nan);teachers={a:np.full((len(t),k),np.nan) for a in (3,6)}
 for v in sorted(t.fold.unique()):
  te=(t.fold==v).to_numpy();tr=~te
  assert not set(t.person[tr])&set(t.person[te]);assert set(t.y[tr])==set(range(k))
  xp=x[tr];tp=t.loc[tr].reset_index(drop=True)
  ii,gid,w,xb=prepare_stream(xp,tp,OOFSEED,v+h*10)
  ce=np.eye(k)[tp.y.to_numpy()[ii]]
  idx=RUN/f'{ds}_{h}_ce_oof_{v}'
  if exists_complete(idx):
   with np.load(idx.with_suffix('.npz'),allow_pickle=False) as a:
    np.testing.assert_array_equal(a['query_row'],t.row.to_numpy()[te]);zz=a['logits']
  else:
   zz,l,st=fit(xb,ce,w,x[te],OOFSEED,k)
   save_model(idx,zz,l,st,query_row=t.row.to_numpy()[te],train_row=t.row.to_numpy()[tr],seed=OOFSEED)
  student[te]=zz
  for a in (3,6):
   g=tp.groupby(['person','y']).ngroup().values;weight=1/np.bincount(g)[g]
   model=ExtraTreesClassifier(n_estimators=128,criterion='entropy',min_samples_leaf=5,max_features='sqrt',class_weight='balanced',random_state=7201,n_jobs=1)
   model.fit(F[tr,:a//3*32],t.y.to_numpy()[tr],sample_weight=weight)
   q=np.sqrt(np.maximum(model.predict_proba(F[te,:a//3*32]),1e-9))
   q[np.arange(len(q)),t.y.to_numpy()[te]]=0;q/=q.sum(1,keepdims=True)
   teachers[a][te]=q
  del xb
 assert np.isfinite(student).all() and all(np.isfinite(v).all() for v in teachers.values())
 save_npz(base,train_row=t.row.to_numpy(),group=t.fold.to_numpy(),student=student,teacher3=teachers[3],teacher6=teachers[6])
 return student,teachers[3],teachers[6]
def targets(t,ii,gid,w,student,q3,q6,seed,k):
 B=.1*(1-1/k); y=t.y.to_numpy();ys=y[ii];eye=np.eye(k)[ys];op=student.copy();op[np.arange(len(op)),y]=-np.inf
 r=op.argmax(1)[ii]
 # Source-only person × action equal-weight teacher class conditional priors.
 g0=t.groupby(['person','y']).ngroup().values;w0=1/np.bincount(g0)[g0]
 R={}
 for a,q in ((3,q3),(6,q6)):
  z=np.eye(k)[y].T@(w0[:,None]*q);R[a]=z/z.sum(1,keepdims=True)
 direction=np.eye(k)[r]-(1-eye-np.eye(k)[r])/(k-2)
 assert np.all(np.abs(direction.sum(1))<1e-10) and np.max(np.abs(direction[np.arange(len(ys)),ys]))==0
 rvec={}
 for a,q in [(3,q3),(6,q6)]:
  d=q[ii,r]-R[a][ys,r];rvec[a]=direction*d[:,None]
 # Normalize and center in actual presented (person,action) group; within group weights constant.
 sr=direction.copy();res={};rng=np.random.default_rng([seed,9901])
 for key in [3,6,'student']:res[key]=np.zeros_like(direction)
 doses=[];same=[];sh={a:np.zeros_like(direction) for a in (3,6)}
 for g in np.unique(gid):
  ix=np.flatnonzero(gid==g);assert np.all(ys[ix]==ys[ix[0]])
  for k0,v in [(3,rvec[3]),(6,rvec[6]),('student',sr)]:
   res[k0][ix]=v[ix]-np.average(v[ix],axis=0,weights=w[ix])
  n6=np.sqrt(np.mean(np.sum(res[6][ix]**2,axis=1)));ns=np.sqrt(np.mean(np.sum(res['student'][ix]**2,axis=1)))
  # Treat floating point cancellation around a theoretically constant direction as zero.
  if ns<1e-12:res['student'][ix]=0
  else:res['student'][ix]*=n6/ns
  n3=np.sqrt(np.mean(np.sum(res[3][ix]**2,axis=1)))
  common=min(n3,n6)
  if common<1e-12:
   common=0.;res[3][ix]=0;res[6][ix]=0;res['student'][ix]=0
  else:
   res[3][ix]*=common/n3;res[6][ix]*=common/n6;res['student'][ix]*=common/n6
  # Largest common multiplier up to 1/2, keeping every probability nonnegative.
  base=R[3][ys[ix[0]]];bound=.5
  for a in (3,6,'student'):
   v=res[a][ix];mi=v.min(0);bad=mi<0
   if bad.any():bound=min(bound,float(np.min(-base[bad]/mi[bad]))*.95)
  for a in (3,6,'student'):res[a][ix]*=max(0.,bound)
  perm=rng.permutation(ix)
  for a in (3,6):sh[a][ix]=res[a][perm]
  doses.append((int(g),float(bound),float(common),int(len(ix)),int(len(np.unique(r[ix]))),int(np.sum(perm==ix))))
 base=(1-B)*eye+B*R[3][ys]
 out={'LS10':.9*eye+.1/k,'P3':base,'P6':(1-B)*eye+B*R[6][ys]}
 for a in (3,6):
  out[f'Match{a}']=base+B*res[a];out[f'Shuffle{a}']=base+B*sh[a]
 out['StudentOnly']=base+B*res['student']
 qa={}
 for a,v in out.items():
  assert v.min()>-1e-9 and np.max(abs(v.sum(1)-1))<1e-9 and np.max(abs(v[np.arange(len(ys)),ys]-(1-B)))<1e-9
  delta=v-base
  mean=np.max(np.abs([np.average(delta[gid==g],axis=0,weights=w[gid==g]) for g in np.unique(gid)]))
  if a not in ['LS10','P6']:assert mean<1e-10
  qa[a]=dict(max_group_drift=float(mean),tv=float(np.average(abs(delta).sum(1)/2,weights=w)),rms=float(np.sqrt(np.average(np.sum(delta**2,axis=1),weights=w))),target_sha256=sha_bytes(v),rival_mass_delta=float(np.average(delta[np.arange(len(ys)),r],weights=w)),rival_positive=float(np.average(delta[np.arange(len(ys)),r]>1e-10,weights=w)),rival_negative=float(np.average(delta[np.arange(len(ys)),r]<-1e-10,weights=w)),rival_abs_delta=float(np.average(abs(delta[np.arange(len(ys)),r]),weights=w)))
 for a in (3,6):
  assert abs(qa[f'Match{a}']['rms']-qa[f'Shuffle{a}']['rms'])<1e-10
 return out,qa,np.array(doses),r,R
def score_once():
 rows=[]
 for ds in DATASETS:
  for h in (1,2,3):
   for seed in SEEDS:
    for arm in ARMS:
     p=RUN/f'{ds}_{h}_{seed}_{arm}.npz'
     if not p.exists():return
     with np.load(p,allow_pickle=False) as d:
      z=d['logits'];y=d['y'];person=d['subject'];pred=z.argmax(1);logp=z-np.logaddexp.reduce(z,axis=1)[:,None]
      for pid in np.unique(person):
       i=person==pid; rows.append(dict(ds=ds,h=h,seed=seed,arm=arm,person=int(pid),n=int(i.sum()),f1=100*f1_score(y[i],pred[i],average='macro',zero_division=0),acc=100*np.mean(pred[i]==y[i]),nll=float(-logp[np.arange(len(y)),y][i].mean())))
 f=pd.DataFrame(rows);f.to_csv(HERE/'person_scores.csv',index=False)
 f.groupby(['ds','arm'])[['f1','acc','nll']].mean().to_csv(HERE/'levels.csv')
 p=f.pivot(index=['ds','person','seed'],columns='arm',values=['f1','acc','nll'])
 rows=[]
 for a,b in [('Match3','Shuffle3'),('Match6','Shuffle6'),('Match6','Match3'),('Match6','P3'),('Match6','P6'),('Match6','LS10'),('Match6','StudentOnly'),('P6','P3'),('StudentOnly','P3')]:
  d=(p.xs(a,axis=1,level=1)-p.xs(b,axis=1,level=1)).groupby(['ds','person']).mean();means=d.groupby('ds').mean()
  rng=np.random.default_rng(37109);draw=[]
  for ds,g in d.groupby('ds'):
   x=g.to_numpy();draw.append(x[rng.integers(0,len(x),(10000,len(x)))].mean(1))
  bb=np.mean(draw,axis=0);m=means.mean()
  for j,metric in enumerate(d.columns):
   rows.append(dict(contrast=a+'-'+b,metric=metric,main_equal=m[metric],lo=np.quantile(bb[:,j],.025),hi=np.quantile(bb[:,j],.975),**{k:means.loc[k,metric] for k in means.index}))
 pd.DataFrame(rows).to_csv(HERE/'contrasts.csv',index=False)
 print('PILOT_COMPLETE',len(f),flush=True)
def main():
 print(torch.__version__,torch.cuda.get_device_name(),flush=True)
 for ds in DATASETS:
  d,x=read(ds);k=d.y.nunique();assert set(d.fold)=={1,2,3}
  F=teacher_features(x)
  raw=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous();raw/=raw.square().mean((1,2),keepdim=True).sqrt()
  print('DATA',ds,len(d),d.person.nunique(),[(h,int((d.fold==h).sum())) for h in (1,2,3)],flush=True)
  for h in (1,2,3):
   m=(d.fold!=h).to_numpy();t=d[m].reset_index(drop=True);u=d[~m].reset_index(drop=True);assert not set(t.person)&set(u.person)
   student,q3,q6=oof(ds,h,t,raw[m],F[m],k)
   for seed in SEEDS:
    ii,gid,w,xb=prepare_stream(raw[m],t,seed,h)
    qs,qa,doses,r,R=targets(t,ii,gid,w,student,q3,q6,seed,k)
    p=RUN/f'{ds}_{h}_{seed}_recipe.npz'
    hashes=json.dumps(qa,sort_keys=True)
    if p.exists():
     with np.load(p,allow_pickle=False) as a:assert str(a['qa'])==hashes and np.array_equal(a['ii'],ii)
    else:save_npz(p,ii=ii,gid=gid,w=w,rival=r,R3=R[3],R6=R[6],qa=hashes,doses=doses,train_row=t.row.to_numpy())
    print('TARGET',ds,h,seed,[(a,round(v['tv'],6)) for a,v in qa.items()],flush=True)
    for arm in ARMS:
     base=RUN/f'{ds}_{h}_{seed}_{arm}'
     if exists_complete(base):continue
     tic=time.time()
     z,l,st=fit(xb,qs[arm],w,raw[~m],seed,k)
     save_model(base,z,l,st,y=u.y.to_numpy(),subject=u.person.to_numpy(),query_row=u.row.to_numpy(),target_sha256=qa[arm]['target_sha256'])
     print('DONE',ds,h,seed,arm,round(time.time()-tic,1),flush=True)
    del xb
 score_once()
if __name__=='__main__': main()
