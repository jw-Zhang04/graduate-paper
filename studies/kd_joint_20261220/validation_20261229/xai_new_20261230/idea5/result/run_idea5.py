
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import io,zipfile,hashlib,json,sys,itertools,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
from np_student import read_state,forward
D=Path(__file__).resolve().parent
ZP=Path(sys.argv[1]); IP=Path(sys.argv[2])
zz=zipfile.ZipFile(ZP); ii=zipfile.ZipFile(IP)
SHA=lambda b:hashlib.sha256(b).hexdigest()
AH=lambda x:SHA(np.ascontiguousarray(x).tobytes())
NEW_HASH='0fef2e1618905789634d7929ab67907fc9c7dfb251ce3a80f1bfd1e8f119fff2'
assert SHA(ZP.read_bytes())==NEW_HASH
source_file_sha=SHA(IP.read_bytes())
def npz(z,n): return np.load(io.BytesIO(z.read(n)),allow_pickle=False)
def readcsv(z,n): return pd.read_csv(io.BytesIO(z.read(n)),compression='gzip' if n.endswith('.gz') else None)
def read_json(z,n):return json.loads(z.read(n))
def Wdir(h,r,W):return (r*W[:,None]).T@h
def endpoint_change(head,delta,y,k):return np.einsum('ij,ij->i',head,delta[y]-delta[k])
def lin_corr(v,u):
 v=v-v.mean(axis=-1,keepdims=True);u=u-u.mean()
 den=np.sqrt((v*v).sum(-1)*np.dot(u,u))
 return np.divide(v@u,den,out=np.full_like(den,np.nan,dtype=float),where=den>1e-20)
def center_valid(v,y,k,p):
 keep=np.zeros(len(p),bool);out=v.copy()
 for _,idx in pd.DataFrame(dict(p=p,y=y,k=k)).groupby(['p','y','k']).groups.items():
  ix=np.asarray(idx)
  if len(ix)>=3: keep[ix]=True;out[...,ix]-=out[...,ix].mean(axis=-1,keepdims=True)
 return out,keep
def per_person_corr(pred,actual,persons,y,k):
 pred0,keep=center_valid(pred,y,k,persons);actual0,keep2=center_valid(actual,y,k,persons);assert np.array_equal(keep,keep2)
 for p in np.unique(persons):
  q=persons==p; ix=q&keep
  if not ix.any():continue
  yield int(p),int(ix.sum()),lin_corr(pred0[...,ix],actual0[ix]),lin_corr(pred[...,q],actual[q]),np.mean(np.sign(pred[...,q])==np.sign(actual[q]),axis=-1)
def shuffle_null(r,g,W,rng,n):
 out=np.empty((n,*r.shape));moved=[];meanerr=[];energyerr=[]
 for group in np.unique(g):
  ix=np.flatnonzero(g==group);wg=W[ix];rr=r[ix];mu=np.average(rr,axis=0,weights=wg)
  base=rr-mu;E=np.sum(wg[:,None]*base**2);mass=wg.sum()
  for j in range(n):
   order=rng.permutation(len(ix))
   v=rr[order];center=v-np.average(v,axis=0,weights=wg);En=np.sum(wg[:,None]*center**2)
   new= center*np.sqrt(E/En)+mu if E>1e-30 and En>1e-30 else rr.copy()
   out[j,ix]=new
   meanerr.append(np.max(abs(np.average(new,axis=0,weights=wg)-mu)))
   energyerr.append(abs(np.sum(wg[:,None]*(new-mu)**2)-E))
 assert max(meanerr)<1e-12 and max(energyerr)<1e-12
 move=np.average(np.linalg.norm(out-r[None],axis=2)>1e-10,axis=1,weights=W)
 return out,dict(null_weighted_mean_error=max(meanerr),null_centered_energy_abs_error=max(energyerr),null_mean_moved_mass=float(move.mean()),null_min_moved_mass=float(move.min()))
def finite_check(head,W,r,st,D0,y,k,H,base):
 theta=np.c_[st['head.weight'].astype(float),st['head.bias'].astype(float)]
 p=head@theta.T
 probs=np.exp(p-logsumexp(p,axis=1)[:,None]);rE=r-probs*r.sum(1,keepdims=True)
 De=Wdir(head,rE,W); norm=np.linalg.norm(De);assert norm>0
 U=De/norm
 def f(t):
  z=head@(theta+t*U).T
  ls=z-logsumexp(z,axis=1)[:,None]
  return -np.sum(W[:,None]*r*ls)
 ret=dict(exact_normalized_static_gradient_norm=float(norm),static_roundoff_direction_error=float(np.max(abs(D0-De))))
 for eta in [1e-4,1e-3]:
  fd=(f(eta)-f(-eta))/(2*eta);ret[f'fd_ce_error_{eta:g}']=float(abs(fd+norm))
  p1=H@(theta+eta*U).T;p0=H@theta.T
  v=endpoint_change(H,U,y,k)
  mx=float(abs(((p1-p0)[np.arange(len(y)),y]-(p1-p0)[np.arange(len(y)),k])/eta-v).max())
  ret[f'fd_margin_error_{eta:g}']=mx;assert mx<1e-9 and abs(fd+norm)<5e-8
 return ret
def main():
 cells=[];rows=[];contrib=[];input_receipts=[]
 nnull=99
 for di,ds in enumerate(['AICOS','MOT','WISDM']):
  src='deliverable/06_static_recipient_probe/source/'
  t=readcsv(ii,src+ds+'_train_source_rows.csv.gz');e=readcsv(ii,src+ds+'_eval_source_rows.csv.gz')
  x=np.load(io.BytesIO(ii.read(f'work/static_probe/{ds}_t.npy')),allow_pickle=False);qx=np.load(io.BytesIO(ii.read(f'work/static_probe/{ds}_e.npy')),allow_pickle=False)
  input_receipts.append(dict(ds=ds,train_hash=AH(x),eval_hash=AH(qx),train_rows=len(t),eval_rows=len(e),train_ledger_sha=SHA(ii.read(src+ds+'_train_source_rows.csv.gz')),eval_ledger_sha=SHA(ii.read(src+ds+'_eval_source_rows.csv.gz'))))
  assert set(t.fold)==set(e.fold)=={1,2,3}
  rc=read_json(zz,f'prepared/{ds}_receipt.json')
  assert AH(x)==rc['train_sha256'] and AH(qx)==rc['eval_sha256']
  for li,lane in enumerate(['T12_V3','T13_V2','T23_V1']):
   ta=t.fold.isin(map(int,lane[1:3])).to_numpy();ea=e.fold.eq(int(lane[-1])).to_numpy()
   tt=t[ta].reset_index(drop=True);ee=e[ea].reset_index(drop=True);xx=x[ta];qq=qx[ea]
   assert set(tt.person).isdisjoint(ee.person)
   for si,seed in enumerate([25101,25102]):
    tag=f'{ds}_{lane}_s{seed}';p=f'endpoints/{tag}/';b=dict(ds=ds,lane=lane,seed=seed)
    h=read_json(zz,p+'COMPLETE.json');design=read_json(zz,p+'design.json')
    assert h['models']==4 and h['updates']==4800 and not design['outer_h0_opened']
    assert AH(xx)==design['train_matrix_sha256'] and AH(qq)==design['query_matrix_sha256']
    if len(sys.argv)>3 and tag!=sys.argv[3]:continue
    cell_train=readcsv(zz,p+'train_original_windows.csv');cell_q=readcsv(zz,p+'query_original_windows.csv')
    for c in ['manifest_row','y','person','fold']:
     np.testing.assert_array_equal(tt[c],cell_train[c]);np.testing.assert_array_equal(ee[c],cell_q[c])
    assert SHA(zz.read(p+'train_targets.npz'))==h['target_pack_sha256']
    assert SHA(zz.read(p+'validation_logits.npz'))==h['logits_sha256']
    targets=npz(zz,p+'train_targets.npz');ends=npz(zz,p+'validation_logits.npz')
    for n,c in [('original_window_id','manifest_row'),('person','person'),('y','y')]:np.testing.assert_array_equal(ends[n],ee[c])
    u=targets['row_id'];w=targets['w'].astype(float);W=np.bincount(u,w,minlength=len(tt));W/=W.sum(); wn=w/w.sum()
    assert (W>0).all() and w.shape==(115200,) and np.max(abs(w.reshape(1200,96).sum(1)-1))<=max(2e-7,design["actual_normalized_batch_sum_max_error"]+1e-12)
    for n,c in [('original_window_id','manifest_row'),('person','person'),('y','y')]:np.testing.assert_array_equal(targets[n],tt[c].to_numpy()[u])
    group=targets['group'];first=np.full(len(tt),-1);first[u]=group;np.testing.assert_array_equal(first[u],group)
    assert (first>=0).all()
    # Endpoint anchor; never load an older-flow state.
    pt=zz.read(p+'M6.pt');rec=read_json(zz,p+'M6.json');assert SHA(pt)==rec['pt_sha256']
    st=read_state(pt);assert st['arm']=='M6' and st['seed']==seed and st['lane']==lane and st['ds']==ds
    hf,ztrain=forward(xx,st['state_dict']);hq,zq=forward(qq,st['state_dict'])
    replay=float(abs(zq-ends['M6']).max());assert replay<2e-5
    np.testing.assert_array_equal(zq.argmax(1),ends['M6'].argmax(1))
    H=np.c_[hf.astype(float),np.ones(len(hf))];Q=np.c_[hq.astype(float),np.ones(len(hq))]
    y=ends['y'];qpeople=ends['person'];ky=ends['M6'].copy();ky[np.arange(len(y)),y]=-np.inf;k=ky.argmax(1)
    base=ends['M6'].astype(float)
    changes={}
    for a in ['S6','Qhalf']:
     dz=ends[a].astype(float)-base;changes[a]=dz[np.arange(len(y)),y]-dz[np.arange(len(y)),k]
    pairs=[('S6','M6'),('M6','P6'),('S3','M3'),('M3','P3'),('Qhalf','M6')]
    R={}
    for a1,a2 in pairs:
     d=targets[a1].astype(float)-targets[a2].astype(float)
     v=np.zeros((len(tt),d.shape[1]));np.add.at(v,u,d*wn[:,None]);mean=v/W[:,None]
     assert abs(mean.sum(1)).max()<1e-6
     if a1[0] in 'SQ':assert np.max(abs(mean[np.arange(len(tt)),tt.y.to_numpy()]))<1e-7
     R[a1+'-'+a2]=mean
    r=R['S6-M6'];group_mean_max=max(np.max(abs(np.average(r[first==g],axis=0,weights=W[first==g]))) for g in np.unique(first))
    assert group_mean_max<1e-7
    null,checks=shuffle_null(r,first,W,np.random.default_rng(np.random.SeedSequence([612300,di,li,si])),nnull)
    # A single predeclared null aggregation with same per-group mean and centered norm. Not simplex soft labels.
    pr_true=endpoint_change(Q,Wdir(H,r,W),y,k)
    prs={'S6-M6':pr_true,'anchor_margin':base[np.arange(len(y)),y]-base[np.arange(len(y)),k]}
    for name,rr in R.items():
      prs[name]=endpoint_change(Q,Wdir(H,rr,W),y,k)
    for j,rr in enumerate(null):prs[f'null{j:02d}']=endpoint_change(Q,Wdir(H,rr,W),y,k)
    nt=Wdir(H,r,W)
    check=finite_check(H,W,r,st['state_dict'],nt,y,k,Q,base)
    # Train-person/action decomposition over the frozen same endpoint. One exact static direction per group.
    pieces=[]
    for (person,action),ix in tt.groupby(['person','y']).groups.items():
     j=np.asarray(ix);dd=Wdir(H[j],r[j],W[j]);pieces.append(dd)
     pp=endpoint_change(Q,dd,y,k)
     for tp in np.unique(qpeople):
      v=qpeople==tp
      contrib.append(dict(**b,train_person=int(person),train_action=int(action),train_original_windows=len(j),train_presentation_weight=float(W[j].sum()),query_person=int(tp),mean_margin_direction=float(pp[v].mean()),mean_abs_margin_direction=float(abs(pp[v]).mean()),direction_norm=float(np.linalg.norm(dd))))
    assert np.max(abs(np.sum(pieces,axis=0)-nt))<1e-12
    for arm,actual in changes.items():
     pred=np.stack(list(prs.values()))
     for p1,nwin,center,raw,sign in per_person_corr(pred,actual,qpeople,y,k):
      for ix,name in enumerate(prs):
       rows.append(dict(**b,actual=arm+'-M6',predictor=name,person=p1,eligible_windows=nwin,centered_r=float(center[ix]),raw_r=float(raw[ix]),sign_concordance=float(sign[ix])))
    cells.append(dict(**b,source_train_original=len(tt),val_original=len(ee),source_persons=tt.person.nunique(),val_persons=ee.person.nunique(),real_group_weighted_mean_error=float(group_mean_max),replay_logits_max_error=replay,allocation_half_head_error=float(abs(Wdir(H,R['Qhalf-M6'],W)-nt*.5).max()),**checks,**check))
    print('COMPLETE',tag,'replay',replay,'fd',check['fd_ce_error_0.0001'],'null move',checks['null_mean_moved_mass'],flush=True)
 out=D/('pilot' if len(sys.argv)>3 else 'full');out.mkdir(exist_ok=True)
 pd.DataFrame(rows).to_csv(out/'person_scores.csv.gz',index=False,float_format='%.12g')
 pd.DataFrame(cells).to_csv(out/'cell_qa.csv',index=False,float_format='%.12g')
 pd.DataFrame(contrib).to_csv(out/'train_person_action_attribution.csv.gz',index=False,float_format='%.12g')
 pd.DataFrame(input_receipts).to_csv(out/'input_receipts.csv',index=False)
 print('CELLS',len(cells),flush=True)
if __name__=='__main__':main()
