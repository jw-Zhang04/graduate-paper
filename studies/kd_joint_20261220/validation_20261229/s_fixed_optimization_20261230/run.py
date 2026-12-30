"""Frozen 25K source-only residual midpoint experiment; all outputs in this new directory."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,copy,hashlib,json,time,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.special import logsumexp
from sklearn import __version__ as skver
from prepare import loadmeta,sha,ah,D,BASE,S
sys.path.insert(0,str(BASE/'deliverable/07_pms_supervision'))
import native_recipe as ref
assert sha(Path(ref.__file__))=='6269eae87f92b541279f3bccd007601379f985aab2e845f9c335b1fc06a72d31'
ARMS=('P3','M6','S6','Qhalf')
DS=('MOT','AICOS','WISDM')
SEEDS=(25101,25102)
LANES=('T12_V3','T13_V2','T23_V1')
N=1200;BS=96
def jwrite(p,val):
 p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(val,indent=2,sort_keys=True));os.replace(tmp,p)
def writecsv(p,df):
 p.parent.mkdir(exist_ok=True,parents=True)
 df.to_csv(p,index=False,float_format='%.12g')
def pack(p,**d):
 p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_suffix('.partial')
 with open(tmp,'wb') as f:np.savez_compressed(f,**d)
 os.replace(tmp,p)
def st_hash(state):
 h=hashlib.sha256()
 for k,v in sorted(state.items()):
  a=v.cpu().numpy();h.update(str((k,a.shape,a.dtype)).encode()+b'\0'+a.tobytes())
 return h.hexdigest()
def source(ds,lane):
 t,e,r=loadmeta(ds);K=t.y.nunique();p=tuple(map(int,lane[1:3]));h=int(lane[-1]);assert {h,*p}=={1,2,3}
 W=D/'prepared';raw=np.load(W/f'{ds}_raw.npy',mmap_mode='r')
 if ds=='MOT':raw=raw.transpose(0,2,1)
 ev=np.load(W/f'{ds}_eval.npy',mmap_mode='r')
 rc=json.loads((W/f'{ds}_receipt.json').read_text())
 assert ah(raw)==r['physical_train_6_sha256']==rc['physical_train_6_sha256'] and ah(ev)==r['physical_eval_3_sha256'] and list(raw.strides)==r['physical_train_strides']
 for mode in ('train','eval'):assert sha(S/f'{ds}_{mode}_source_rows.csv.gz')==rc['source_ledger_hashes'][mode]
 norm=np.load(BASE/'work/static_probe'/f'{ds}_t.npy',mmap_mode='r');qnorm=np.load(BASE/'work/static_probe'/f'{ds}_e.npy',mmap_mode='r')
 assert ah(norm)==r['train_sha256'] and ah(qnorm)==r['eval_sha256']
 assert np.isfinite(norm).all() and np.isfinite(qnorm).all()
 t['physical_start']=np.load(W/f'{ds}_starts.npy')
 take=t.fold.isin(p).to_numpy();held=e.fold.eq(h).to_numpy()
 t=t[take].copy().reset_index(drop=True);e=e[held].copy().reset_index(drop=True)
 assert set(t.fold)==set(p) and set(e.fold)=={h} and set(t.person).isdisjoint(e.person)
 assert t.groupby('person').y.nunique().eq(K).all() and e.groupby('person').y.nunique().eq(K).all()
 return t,raw[take],torch.from_numpy(norm[take].copy()),e,torch.from_numpy(qnorm[held].copy()),rc
def waves(raw,ids,views,key,s,K):
 torch.manual_seed(101*s+key);net=ref.Student('motion',K);ones=torch.ones((BS,net.head.in_features))
 scale=np.sqrt((raw[:,:,:3]*raw[:,:,:3]).mean((1,2),keepdims=True));r=torch.from_numpy(raw.transpose(0,2,1).copy());maxerr=0.;buf=[]
 for j,b in enumerate(ids):
  state=torch.get_rng_state();a=ref.augment(r[b,:3]);torch.set_rng_state(state);g=ref.augment(r[b,3:]);net.drop(ones)
  err=(a/torch.from_numpy(scale[b.numpy()])-views[j]).abs().max().item();maxerr=max(err,maxerr);assert err<2e-5
  buf.append(torch.cat([a,g],1).transpose(1,2).contiguous().numpy())
  if len(buf)==20 or j==len(ids)-1:
   start=j-len(buf)+1;yield start*BS,(j+1)*BS,np.concatenate(buf),maxerr;buf=[]
def trees(t,raw,x,ds,key,K):
 sub=ref.partition(ds,t);f=ref.teacher_features(raw);owner=ref.groups(t.assign(fold=sub),f[:,:32],ref.DATA.index(ds))['Signal']
 ids,v,_=ref.replay_inputs(x,key,24800,(len(x)+95)//96,K);streams=np.concatenate([u for _,_,u,_ in waves(raw,ids,v,key,24800,K)]);idx,first=np.unique(ids.numpy().ravel(),return_index=True);np.testing.assert_array_equal(idx,np.arange(len(x)));extra=ref.teacher_features(streams[first]);models={}
 for j in range(4):
  for c in (32,64):
   models[j,c]=ref.fit_tree(t,sub,f,extra,j,c);np.testing.assert_array_equal(models[j,c].classes_,np.arange(K))
  assert set(t.person[sub==j]).isdisjoint(t.person[sub!=j])
 return sub,owner,models
def scores(raw,sub,models,ids,v,key,s,K):
 zs={a:np.empty((ids.numel(),K),dtype='f') for a in [3,6]};both=sub[ids.numpy().ravel()]
 for lo,hi,wave,err in waves(raw,ids,v,key,s,K):
  feat=ref.teacher_features(wave)
  for j in range(4):
   use=both[lo:hi]==j
   if not use.any():continue
   for a,c in [(3,32),(6,64)]:zs[a][lo:hi][use]=ref.soften(models[j,c].predict_proba(feat[use,:c]).astype('f'))
 assert all(np.isfinite(z).all() and (z>0).all() for z in zs.values());return zs,err
def design(t,ids,owner,te,K):
 B=.1*(1-1/K)
 opts=ref.generalized_targets(t,ids,te,owner,[(q+str(a),.1) for a in (3,6) for q in ['Prior','SFixed']])
 fr,w,one,_=ref.rows(t,ids,te[3]);yy=fr.y.to_numpy();part=fr.assign(person=owner[ids.ravel()]);g=part.groupby(['person','y']).ngroup().to_numpy()
 qs={};rowspec={}
 for a in (3,6):
  P=opts['Prior'+str(a),.1];S=opts['SFixed'+str(a),.1];rw=ref.total(te[a]*(1-one),yy,w);rw/=rw.sum(1,keepdims=True);rho=rw[yy]
  m=.5*ref.balance_mass(ref.teacher_parts(te[a],part)[2],g,w,2*B);M=(one*(1-m[:,None])+m[:,None]*rho).astype('f')
  ix=np.arange(len(yy)),yy;np.testing.assert_array_equal(M[ix],S[ix]);assert abs(((1-one)*S.astype(float)).sum(1)-m).max()<5e-8
  qs.update({'P'+str(a):P,'M'+str(a):M,'S'+str(a):S});rowspec[a]=(rw,m)
 Q=((qs['S6'].astype(float)+qs['M6'].astype(float))*.5).astype('float32');Q[ix]=qs['S6'][ix];qs['Qhalf']=Q
 M=qs['M6'].astype(float);SS=qs['S6'].astype(float);P=qs['P6'].astype(float);Q=Q.astype(float)
 size=np.bincount(g,w)
 group=lambda q:ref.total(q,g,w)/size[:,None]
 resid=np.max(abs(Q-M-.5*(SS-M)));maxgroup=max(abs(group(Q-M)).max(),abs(group(Q-P)).max(),abs(group(SS-M)).max());rowmass=abs(((Q-SS)*(1-one)).sum(1)).max()
 assert resid<5e-8 and maxgroup<1e-7 and rowmass<5e-8 and np.array_equal(Q[ix],SS[ix])
 for a,q in qs.items():
  assert q.min()>=0 and abs(q.sum(1,dtype=float)-1).max()<2e-7 and abs(np.average((q*(1-one)).sum(1),weights=w)-B)<1e-7
 sq=lambda v:float(np.average((v*v).sum(1),weights=w))
 audit=dict(B=B,max_residual_half_error=float(resid),max_group_delta_mean=float(maxgroup),max_row_mass_diff=float(rowmass),same_true_class_exact=True,weighted_squared_residual_ratio=sq(Q-M)/sq(SS-M),groups=len(size),presentations=len(w),teacher_source='original raw+extra OOF separate people')
 return qs,(fr,w,g,one,rowspec),audit
def shared_init(t,ids,v,states,key,s,K):
 torch.manual_seed(101*s+key);net=ref.Student('motion',K,width=2);ones=torch.ones(BS,net.head.in_features);ms=[]
 for state in states:
  torch.set_rng_state(state);ms.append(net.drop(ones))
 masks=torch.stack(ms);lr=(.003*(.55+.45*np.cos(np.pi*np.arange(N)/(N-1)))).astype('f')
 w0=ref.weights(t.person.to_numpy(),t.y.to_numpy(),K)[ids.numpy()]
 wt=torch.from_numpy(w0.astype('f'));actual=(wt/wt.sum(1,keepdim=True)).numpy().ravel()
 return (masks,v,wt,lr,copy.deepcopy(net.state_dict())),actual
def first_grad(share,qs,actual,K,ep):
 masks,v,wt,lr,init=share
 m=ref.Student('motion',K,width=2);m.load_state_dict(init);m.drop=ref.ReplayDropout(masks[0]);m.train()
 captured=[];handle=m.head.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().numpy().copy()))
 z=m(v[0]);handle.remove()
 H=captured[0];w=actual[:BS].astype(float);prob=torch.softmax(z,1).detach().numpy().astype(float);gd={}
 for a in ARMS:
  q=torch.from_numpy(qs[a][:BS]);loss=(wt[0]*torch.nn.functional.cross_entropy(z,q,reduction='none')).sum()/wt[0].sum()
  gg=torch.autograd.grad(loss,(m.head.weight,m.head.bias),retain_graph=True)
  gd[a]=np.concatenate([gg[0].detach().numpy().ravel(),gg[1].detach().numpy().ravel()]).astype(float)
 d=(qs['S6'][:BS].astype(float)-qs['M6'][:BS].astype(float))
 # Exact in real arithmetic: CE gradient difference = weighted(p*delta row-sum - delta target) x h; row-sum term is float32 roundoff.
 gz=w[:,None]*(prob*d.sum(1,keepdims=True)-d);exp=np.r_[(gz.T@H.astype(float)).ravel(),gz.sum(0)]
 observed=gd['S6']-gd['M6'];half=gd['Qhalf']-gd['M6']
 err=float(abs(observed-exp).max());mid=float(abs(half-observed*.5).max())
 assert err<2e-6 and mid<2e-6,(err,mid)
 pack(ep/'first_batch_gradient.npz',head_input=H,probs=prob,actual_weight=w,residual_SminusM=d,expected_ce_gradient_difference=exp,**{f'gradient_{a}':g for a,g in gd.items()})
 return dict(first_head_gradient_identity_maxerror=err,first_half_gradient_maxerror=mid,first_gradient_residual_norm=float(np.linalg.norm(observed)),first_gradient_half_norm=float(np.linalg.norm(half)),first_gradient_ratio=float(np.linalg.norm(half)/(np.linalg.norm(observed)+1e-30)))
def train(share,qs,a,qry,K,ep,ds,lane,seed):
 masks,v,wt,lr,init=share;pt=ep/f'{a}.pt';pf=ep/f'{a}.npy';rec=ep/f'{a}.json'
 if pt.exists() and pf.exists() and rec.exists():
  r=json.loads(rec.read_text());assert r['pt_sha256']==sha(pt) and r['logits_sha256']==sha(pf) and r['target_sha256']==ah(qs[a]) and r['query_sha256']==ah(qry.numpy());return np.load(pf,allow_pickle=False)
 tm=time.monotonic();m=ref.Student('motion',K,width=2);m.load_state_dict(init);drop=ref.ReplayDropout(masks[0]);m.drop=drop;m.train()
 o=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01,foreach=False,fused=False)
 q=torch.from_numpy(qs[a].reshape(N,BS,K));trace=[]
 print('FIT_START',ds,lane,seed,a,flush=True)
 for j in range(N):
  o.param_groups[0]['lr']=float(lr[j]);drop.mask=masks[j];o.zero_grad(set_to_none=True)
  z=m(v[j]);cost=(wt[j]*torch.nn.functional.cross_entropy(z,q[j],reduction='none')).sum()/wt[j].sum()
  cost.backward();o.step()
  if j in (0,299,599,899,1199):trace.append([j,float(cost.detach())])
 assert int(m.conv[1].num_batches_tracked)==N and torch.isfinite(cost)
 state=copy.deepcopy(m.state_dict());m.eval()
 with torch.inference_mode():zz=np.concatenate([m(x).numpy() for x in qry.split(512)])
 assert zz.shape==(len(qry),K) and np.isfinite(zz).all()
 tmp=pt.with_suffix('.partial');torch.save(dict(identity='NEW_25K_QHALF_SOURCE_CPU',classes=K,width=2,steps=N,ds=ds,seed=seed,lane=lane,arm=a,state_dict=state),tmp);os.replace(tmp,pt)
 mp=ref.Student('motion',K,width=2);mp.load_state_dict(torch.load(pt,weights_only=True)['state_dict']);mp.eval()
 with torch.inference_mode():zr=np.concatenate([mp(x).numpy() for x in qry.split(512)])
 np.testing.assert_array_equal(zz,zr)
 np.save(pf,zz)
 jwrite(rec,dict(steps=N,trace=trace,seconds=time.monotonic()-tm,state_sha256=st_hash(state),pt_sha256=sha(pt),logits_sha256=sha(pf),target_sha256=ah(qs[a]),query_sha256=ah(qry.numpy()),replay_bit_equal=True))
 print('FIT_END',ds,lane,seed,a,round(time.monotonic()-tm,2),flush=True)
 return zz
def lane_run(ds,lane,s,data,ttree):
 t,raw,x,e,qry,rc=data;K=t.y.nunique();sub,owner,models=ttree;key=20+10*int(lane[1])+int(lane[2]);tag=f'{ds}_{lane}_s{s}';ep=D/'endpoints'/tag;ep.mkdir(exist_ok=True,parents=True)
 if (ep/'COMPLETE.json').exists():
  h=json.loads((ep/'COMPLETE.json').read_text());assert h['models']==4 and h['logits_sha256']==sha(ep/'validation_logits.npz') and h['target_pack_sha256']==sha(ep/'train_targets.npz');return
 ids,v,states=ref.replay_inputs(x,key,s,N,K);te,syncerr=scores(raw,sub,models,ids,v,key,s,K);qs,spec,audit=design(t,ids.numpy(),owner,te,K)
 fr,w,g,one,rowspec=spec;share,actual=shared_init(t,ids,v,states,key,s,K);masks,_,wt,lr,init=share
 np.testing.assert_array_equal(w,(ref.weights(t.person.to_numpy(),t.y.to_numpy(),K)[ids.numpy()]/ref.weights(t.person.to_numpy(),t.y.to_numpy(),K)[ids.numpy()].sum(1,keepdims=True)).ravel())
 wa=actual.astype(float);size=np.bincount(g,wa);actual_group=max(abs(ref.total(qs['Qhalf'].astype(float)-qs['P6'],g,wa)/size[:,None]).max(),abs(ref.total(qs['S6'].astype(float)-qs['M6'],g,wa)/size[:,None]).max())
 assert actual_group<1e-7 and abs(wa-w).max()<2e-7
 audit.update(actual_group_maxerror=float(actual_group),actual_w_minus_construction_max=float(abs(wa-w).max()),actual_normalized_batch_sum_max_error=float(abs(actual.reshape(N,BS).sum(1,dtype=float)-1).max()),syncerr=float(syncerr))
 audit.update(first_grad(share,qs,actual,K,ep))
 writecsv(ep/'train_original_windows.csv',t.assign(signal_owner=owner,teacher_sub=sub))
 writecsv(ep/'query_original_windows.csv',e)
 pack(ep/'train_targets.npz',row_id=ids.numpy().ravel(),original_window_id=t.manifest_row.to_numpy()[ids.numpy().ravel()],person=fr.person.to_numpy(),y=fr.y.to_numpy(),group=g,w=wa,design_weight=w,teacher_oof_3=te[3],teacher_oof_6=te[6],mass3=rowspec[3][1],mass6=rowspec[6][1],rho3=rowspec[3][0],rho6=rowspec[6][0],**qs)
 jwrite(ep/'design.json',dict(ds=ds,lane=lane,seed=s,classes=K,parameters=sum(p.numel() for p in ref.Student('motion',K,width=2).parameters()),source_train_fold=[int(lane[1]),int(lane[2])],source_valid_fold=int(lane[-1]),train_people=sorted(set(map(int,t.person))),query_people=sorted(set(map(int,e.person))),source_receipt_sha256=sha(D/'prepared'/f'{ds}_receipt.json'),train_matrix_sha256=ah(x.numpy()),query_matrix_sha256=ah(qry.numpy()),ids_sha256=ah(ids.numpy()),dropout_sha256=ah(masks.numpy()),views_sha256=ah(v.numpy()),initial_state_sha256=st_hash(init),seed_251xx=True,trainer_sha256=sha(Path(__file__)),protocol_sha256=sha(D/'PROTOCOL.md'),native_recipe_sha256=sha(Path(ref.__file__)),torch=str(torch.__version__),numpy=np.__version__,sklearn=skver,outer_h0_opened=False,target_pack_sha256=sha(ep/'train_targets.npz'),**audit))
 print('DESIGN_READY',tag,ep/'train_targets.npz',flush=True)
 zz={a:train(share,qs,a,qry,K,ep,ds,lane,s) for a in ARMS}
 pack(ep/'validation_logits.npz',original_window_id=e.manifest_row.to_numpy(),person=e.person.to_numpy(),y=e.y.to_numpy(),**zz)
 jwrite(ep/'COMPLETE.json',dict(models=len(ARMS),updates=N*len(ARMS),ds=ds,lane=lane,seed=s,logits_sha256=sha(ep/'validation_logits.npz'),target_pack_sha256=sha(ep/'train_targets.npz')))
 print('CELL_COMPLETE',tag,flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--ds',required=True,choices=DS);p.add_argument('--lanes',nargs='+',choices=LANES,default=LANES);p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 assert str(torch.__version__)=='2.7.1+cpu'
 for lane in a.lanes:
  key=20+10*int(lane[1])+int(lane[2]);data=source(a.ds,lane)
  need=[s for s in a.seeds if not (D/'endpoints'/f'{a.ds}_{lane}_s{s}'/'COMPLETE.json').exists()]
  if not need:continue
  print('TREES_START',a.ds,lane,flush=True)
  ttree=trees(*data[:3],a.ds,key,data[0].y.nunique())
  for s in need:lane_run(a.ds,lane,s,data,ttree)
if __name__=='__main__':main()
