#!/usr/bin/env python3
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,zipfile,io,sys,argparse,itertools,math
from np_student import read_state
HERE=Path(__file__).resolve().parent;ROOT=Path(os.getenv('HAR_ROOT',HERE.parents[2]));SRC=ROOT/'natural_boundary_20261230';DATA=SRC/'deliverable/06_static_recipient_probe/source'
ARMS='LS10 P3 M3 S3 P6 M6 S6'.split();RIV={'MOT':[1,0,1,2,5,4],'KU':[1,0,1,2,5,4],'AICOS':[2,0,3,2,5,4],'WISDM':[2,0,0,4,3]}
sha=lambda b:hashlib.sha256(b).hexdigest()
ah=lambda a:sha(np.ascontiguousarray(a).tobytes())
def rank(*items):return sha('|'.join(map(str,items)).encode())
def load(ds,h):
 z=zipfile.ZipFile(ROOT/(('HAR07' if ds in ('KU','MOT') else 'HAR17')+'_full.zip'));pr=z.namelist()[0].split('/')[0]+'/';read=lambda n:z.read(pr+n)
 r=json.loads((DATA/f'{ds}_receipt.json').read_bytes());T,E=[pd.read_csv(DATA/f'{ds}_{a}_source_rows.csv.gz') for a in ('train','eval')];X,Y=[np.load(SRC/f'work/static_probe/{ds}_{s}.npy',mmap_mode='r') for s in ('t','e')]
 assert ah(X)==r['train_sha256'] and ah(Y)==r['eval_sha256'] and set(T.fold)==set(E.fold)=={1,2,3}
 assert T.manifest_row.is_unique and E.manifest_row.is_unique
 lane='T'+''.join(str(a) for a in (1,2,3) if a!=h)+'_V'+str(h);t=T[T.fold!=h];e=E[E.fold==h]
 meta=pd.read_csv(io.BytesIO(read(f'metadata/{ds}_V{h}_query.csv')));mt=pd.read_csv(io.BytesIO(read(f'metadata/{ds}_{lane[:3]}_train.csv')))
 for a,b in [('person','person'),('y','y'),('native_eval_row','manifest_row'),('paired_row','paired_row')]:np.testing.assert_array_equal(meta[a],e[b])
 np.testing.assert_array_equal(meta.source_fold,h);np.testing.assert_array_equal(mt[['person','y','fold']],t[['person','y','fold']]);assert not set(t.person)&set(e.person)
 qhash=ah(Y[e.index]);dhash=ah(X[t.index])
 if ds=='MOT':assert ah(np.load(SRC/f'work/pms/inputs/MOT_V{h}_query.npy'))==qhash
 return read,lane,t,e,X,Y,qhash,dhash
def model(read,tag,arm,ds,h,sd,qhash,dhash):
 ep=f'endpoints/{tag}/{arm}'
 pt,zz=read(ep+'.pt'),read(ep+'.npy');r=json.loads(read(ep+'.json'));p=json.loads(read(f'metadata/{tag}_provenance.json'))
 assert p['source_metadata']['query_norm_sha256']==qhash and p['source_metadata']['train_norm_sha256']==dhash
 assert sha(pt)==r['pt_sha256'] and sha(zz)==r['logits_sha256'] and r['input_hash']==qhash
 lab=read_state(pt);assert lab['outer_h_excluded']==0 and lab['width']==2 and lab['ds']==ds and lab['seed']==sd and lab['source_validation']==h and lab['arm']==arm
 return lab['state_dict'],np.load(io.BytesIO(zz)),r['pt_sha256']
def net(x,st,need_grad=False,y=None,riv=None):
 x=np.ascontiguousarray(x,dtype='f');n=lambda v:np.sqrt(np.sum(v*v,axis=1,keepdims=True))
 dx=np.diff(x,axis=-1);xn=n(x);dn=n(dx)
 a=np.concatenate((x,xn,np.pad(dn,((0,0),(0,0),(1,0)))),axis=1);tape=[]
 for k in (0,3,6):
  w=st[f'conv.{k}.weight'];f=lambda v:st[f'conv.{k+1}.{v}'][None,:,None];kn=w.shape[-1];L=a.shape[-1]
  t=np.lib.stride_tricks.sliding_window_view(np.pad(a,((0,0),(0,0),(kn//2,kn//2))),kn,axis=-1)[:,:,::2,:]
  q=t.transpose(0,2,1,3);mm=np.ascontiguousarray(q.reshape(q.shape[0]*q.shape[1],-1))@w.reshape(w.shape[0],-1).T
  v=mm.reshape(q.shape[0],q.shape[1],-1).transpose(0,2,1);a=np.maximum((v-f('running_mean'))/np.sqrt(f('running_var')+1e-5)*f('weight')+f('bias'),0)
  if need_grad:tape.append((L,w,f('weight')/np.sqrt(f('running_var')+1e-5),a>0))
 pooled=np.concatenate([a.mean(-1),a.max(-1)],1);z=pooled@st['head.weight'].T+st['head.bias']
 if not need_grad:return a,z
 d=st['head.weight'][y]-st['head.weight'][riv];wmean,wmax=np.split(d,2,axis=1);m=a==a.max(-1,keepdims=True)
 g=wmean[:,:,None]/a.shape[-1]+wmax[:,:,None]*m/m.sum(-1,keepdims=True)
 for L,w,bn,on in reversed(tape):
  g=np.asarray(g*on*bn,dtype='f');B,C,Lout=g.shape;pad=w.shape[-1]//2;gi=np.zeros((B,w.shape[1],L+2*pad),dtype='f');gg=np.ascontiguousarray(g.transpose(0,2,1).reshape(B*Lout,C))
  for j in range(w.shape[-1]):
   vv=(gg@w[:,:,j]).reshape(B,Lout,-1).transpose(0,2,1);gi[:,:,j:j+2*Lout:2]+=vv
  g=gi[:,:,pad:pad+L]
 u=g[:,:3].copy()+g[:,3:4]*np.divide(x,xn,out=np.zeros_like(x),where=xn>0);v=g[:,4:5,1:]*np.divide(dx,dn,out=np.zeros_like(dx),where=dn>0);u[:,:,1:]+=v;u[:,:,:-1]-=v
 return a,z,u
def replay(st,x,old):
 H=[];Z=[]
 for i in range(0,len(x),128):h,z=net(x[i:i+128],st);H.append(h);Z.append(z)
 H,Z=np.concatenate(H),np.concatenate(Z);err=float(abs(Z-old).max());assert err<2e-4 and np.array_equal(Z.argmax(1),old.argmax(1)),err
 return H,Z,err
def desc(a):
 # time on last axis; natural 31 point RF only. shape vector per input segment.
 a=np.asarray(a,dtype='d');mag=np.sqrt(np.sum(a*a,axis=-2));d=np.diff(a,axis=-1);jerk=np.sqrt(np.mean(np.sum(d*d,axis=-2),axis=-1))
 cos=(a[...,:-1]*a[...,1:]).sum(-2)/(mag[...,:-1]*mag[...,1:]+1e-9);turn=(1-np.clip(cos,-1,1)).mean(-1)
 c=a-a.mean(-1,keepdims=True);g=c@c.swapaxes(-2,-1);eig=np.linalg.eigvalsh(g);frac=eig[...,-1]/np.maximum(eig.sum(-1),1e-9)
 return np.stack([mag.mean(-1),mag.std(-1),jerk,turn,frac],axis=-1)
CENTERS=np.arange(13)*8;INTER=np.where((CENTERS>=15)&(CENTERS+15<100))[0]
def patchdesc(x):
 return np.stack([desc(x[:,:,c-15:c+16]) for c in CENTERS[INTER]],axis=1)
def assign(a,bank):
 dd=((a[...,None,:]-bank)**2).sum(-1);return dd.argmin(-1),np.sqrt(dd.min(-1))
def fit_medoids(a,k=8):
 # frozen deterministic actual medoids using farthest-first, then up to 6 cluster means projected to a true member
 ids=[int(np.argmin(((a-np.median(a,axis=0))**2).sum(1)))]
 for _ in range(1,k):
  _,dist=assign(a,a[ids]);ids.append(int(np.argmax(dist)))
 for _ in range(6):
  lab,_=assign(a,a[ids]);new=[]
  for j in range(k):
   c=np.flatnonzero(lab==j);new.append(ids[j] if not len(c) else int(c[np.argmin(((a[c]-a[c].mean(0))**2).sum(1))]))
  if new==ids:break
  ids=new
 return np.array(ids)
def concept(ds,h,read,lane,t,e,X,Y,qhash,dhash):
 out=HERE/'concept';out.mkdir(exist_ok=True)
 bankfile=out/f'{ds}_V{h}_prototypes.csv';a=t.assign(_sort=[rank('conceptv1',ds,h,i) for i in t.manifest_row]).sort_values('_sort').groupby(['person','y']).head(12).sort_index()
 D=patchdesc(X[a.index]);flat=D.reshape(-1,D.shape[-1]);med=np.median(flat,axis=0);scale=np.maximum(np.quantile(flat,.75,axis=0)-np.quantile(flat,.25,axis=0),1e-4);A=(flat-med)/scale;ids=fit_medoids(A);bank=A[ids];_,dst=assign(A,bank);cut=np.quantile(dst,.95)
 q=patchdesc(Y[e.index]);Q=(q-med)/scale;labels,distance=assign(Q,bank);rawlabels=labels.copy();labels[distance>cut]=8
 ass=np.full((len(e),13),9,int);ass[:,INTER]=labels
 # second source bank only source first-half participants; comparison after Hungarian assignment
 ps=sorted(a.person.unique(),key=lambda x:rank('half',ds,h,x));mask=np.repeat(a.person.isin(ps[::2]).to_numpy(),len(INTER));A2=A[mask];ids2=fit_medoids(A2);b2=A2[ids2]
 from scipy.optimize import linear_sum_assignment
 i,j=linear_sum_assignment(((bank[:,None,:]-b2[None,:,:])**2).sum(-1));mapping=np.empty(8,int);mapping[j]=i
 l2,d2=assign(Q,b2);agree=(mapping[l2]==rawlabels)
 br=[]
 for i,j in enumerate(ids):
  w,p=divmod(j,len(INTER));b=a.iloc[w];row=dict(ds=ds,h=h,motif=i,train_native=b.manifest_row,person=b.person,y=b.y,center=int(CENTERS[INTER[p]]),distance_gate=float(cut),count_train=int((assign(A,bank)[0]==i).sum()))
  for k,n in enumerate(['magnitude_mean','magnitude_sd','jerk_rms','turn','eigenratio']):row[n]=float(flat[j,k]);row[n+'_source_median']=float(med[k]);row[n+'_source_iqr']=float(scale[k])
  br.append(row)
 pd.DataFrame(br).to_csv(bankfile,index=False)
 pd.DataFrame(dict(ds=ds,h=h,person=e.person,y=e.y,native=e.manifest_row,coverage=(labels<8).mean(1),half_agreement=agree.mean(1),prototype_distance=distance.mean(1))).to_csv(out/f'{ds}_V{h}_coverage.csv.gz',index=False)
 y=e.y.to_numpy();rv=np.array(RIV[ds])[y];ix=np.arange(len(e));group=e[['person','y']].reset_index(drop=True).groupby(['person','y']).indices
 for sd in (24101,24102):
  tag=f'{ds}_{lane}_s{sd}';done=out/(tag+'.audit.csv')
  if done.exists():continue
  rows=[];bywin=[];audit=[]
  for arm in ARMS:
   st,old,hsh=model(read,tag,arm,ds,h,sd,qhash,dhash);H,Z,err=replay(st,Y[e.index],old)
   d=(st['head.weight'][y]-st['head.weight'][rv]).astype('d');b=(st['head.bias'][y]-st['head.bias'][rv]).astype('d');wm,wx=np.split(d,2,axis=1)
   H=H.astype('d');tie=H==H.max(-1,keepdims=True);mean=wm[:,:,None]*H/H.shape[-1];mx=wx[:,:,None]*H*tie/tie.sum(-1,keepdims=True)
   raw=mean.sum((1,2))+mx.sum((1,2))+b;m=Z[ix,y]-Z[ix,rv];recon=float(abs(raw-m).max());assert np.all(abs(raw-m)<=1e-5+1e-6*abs(m)),recon
   ma=abs(mean).sum(1);xa=abs(mx).sum(1);ms=mean.sum(1);xs=mx.sum(1);den=ma.sum(1)+xa.sum(1)+abs(b);den=np.maximum(den,1e-12)
   audit.append(dict(ds=ds,h=h,seed=sd,arm=arm,queries=len(e),weight_sha=hsh,query_sha=qhash,train_sha=dhash,logit_error=err,margin_error=recon,covered_fraction=float(np.mean(labels<8)),half_bank_agreement=float(agree.mean())))
   for (ps,cl),g in group.items():
    for k in range(10):
     mask=ass[g]==k;pa=mask.any(1);mraw=(ms[g]*mask).sum(1);xraw=(xs[g]*mask).sum(1);sn=(mraw+xraw)/den[g];mins=int(np.argmin(np.where(pa,sn,np.inf))) if pa.any() else -1;maxs=int(np.argmax(np.where(pa,sn,-np.inf))) if pa.any() else -1
     rows.append(dict(ds=ds,h=h,seed=sd,arm=arm,person=ps,y=cl,motif=k,windows=len(g),windows_with_motif=int(pa.sum()),positions=int(mask.sum()),mean_signed=float(np.mean(mraw/den[g])),max_signed=float(np.mean(xraw/den[g])),mean_abs=float(np.mean((ma[g]*mask).sum(1)/den[g])),max_abs=float(np.mean((xa[g]*mask).sum(1)/den[g])),bias_signed=float(np.mean(b[g]/den[g])),bias_abs=float(np.mean(abs(b[g])/den[g])),min_signed=float(sn[mins]) if mins>=0 else np.nan,max_supported_signed=float(sn[maxs]) if maxs>=0 else np.nan,min_native=int(e.manifest_row.iloc[g[mins]]) if mins>=0 else -1,max_native=int(e.manifest_row.iloc[g[maxs]]) if maxs>=0 else -1))
   bywin.append(pd.DataFrame(dict(ds=ds,h=h,seed=sd,arm=arm,person=e.person.to_numpy(),y=y,native=e.manifest_row.to_numpy(),pred=Z.argmax(1),raw_margin=m,mean_abs_share=ma.sum(1)/den,max_abs_share=xa.sum(1)/den,bias_abs_share=abs(b)/den,mean_signed=ms.sum(1)/den,max_signed=xs.sum(1)/den,bias_signed=b/den,edge_abs=((ma+xa)*(ass==9)).sum(1)/den,outside_abs=((ma+xa)*(ass==8)).sum(1)/den)))
  pd.DataFrame(rows).to_csv(out/(tag+'.motifs.csv.gz'),index=False);pd.concat(bywin).to_csv(out/(tag+'.windows.csv.gz'),index=False);pd.DataFrame(audit).to_csv(done,index=False);print('CONCEPT',tag,'models',len(audit),'queries',len(e),'maxerr',max(x['logit_error'] for x in audit),flush=True)

BANDS=[np.array([0]),np.arange(1,3),np.arange(3,9),np.arange(9,51)]
def margin(st,x,y,rv):
 z=net(x,st)[1];return z[np.arange(len(y)),y]-z[np.arange(len(y)),rv]
def ig(st,x,ref,y,rv,n):
 delta=x-ref;g=np.zeros_like(delta,dtype='d');# batched Gauss-Legendre quadrature
 alpha,w=np.polynomial.legendre.leggauss(n);alpha=(alpha+1)/2;w=w/2
 for p in range(0,n,8):
  a=alpha[p:p+8];v=(ref[None]+a[:,None,None,None]*delta[None]).reshape(-1,3,100);yy=np.tile(y,len(a));rr=np.tile(rv,len(a))
  # bound forward memory
  gs=[]
  for i in range(0,len(v),128):gs.append(net(v[i:i+128],st,True,yy[i:i+128],rr[i:i+128])[2])
  v=np.concatenate(gs).reshape(len(a),len(x),3,100);g+=(v*w[p:p+8,None,None,None]).sum(0)
 prod=(np.fft.rfft(delta.astype('d'),norm='ortho')*np.fft.rfft(g,norm='ortho').conj()).real.sum(1);prod[:,1:-1]*=2
 c=np.stack([prod[:,b].sum(1) for b in BANDS],1);tot=(delta*g).sum((1,2));assert np.max(abs(c.sum(1)-tot))<1e-9
 return c
def norm(x):return x/np.maximum(np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True)),1e-12)
def rms(x):return np.sqrt(np.mean(x*x,axis=(1,2)))
def whole_desc(x):
 d=desc(x);p=abs(np.fft.rfft(x,norm='ortho'))**2;p[:,:,1:-1]*=2;v=p.sum(1);ratio=np.stack([v[:,b].sum(1)/v.sum(1) for b in BANDS],1);return np.c_[d,ratio]
def prepare_freq(ds,h,e,t,X,Y):
 # Reuse original pre-outcome query ledger for MOT, others mechanical chronological selection (if run).
 if ds=='MOT':
  zz=zipfile.ZipFile(ROOT/'HAR_20261230_七小时研究_新增数据与复算统一交接.zip')
  lane='T'+''.join(str(a) for a in (1,2,3) if a!=h)+'_V'+str(h)
  p='09_student_xai/frozen_queries.csv' if h==3 else f'16_student_xai_remaining/cells/MOT_{lane}_s24101/frozen_queries.csv'
  q=pd.read_csv(io.BytesIO(zz.read(p)));loc=e.reset_index().set_index('manifest_row');qa=loc.loc[q.native_eval_row]
  np.testing.assert_array_equal(q[['person','y','start']],qa[['person','y','start']]);assert np.array_equal(q.paired_row,qa.paired_row)
  mid=pd.read_csv(io.BytesIO(zz.read('03_teacher_xai/MOT_source_index.csv.gz')),dtype={'record':str},compression='gzip')
  raw=np.load(SRC/'work/teacher_xai/MOT_source.npy',mmap_mode='r');check=json.loads(zz.read('03_teacher_xai/MOT_source_check.json'));assert ah(raw.transpose(0,2,1))==check['physical_float32_contiguous_sha256']
  for pref in ['','R1_','R2_']:
   ix=q[pref+'raw_index'].to_numpy()
   np.testing.assert_array_equal(mid.iloc[ix].train_row,q[pref+'paired_row'])
   np.testing.assert_array_equal(mid.iloc[ix].person,q.person);np.testing.assert_array_equal(mid.iloc[ix].y,q.y)
   np.testing.assert_array_equal(mid.iloc[ix].record.astype(int),q.record)
   np.testing.assert_array_equal(mid.iloc[ix].start,q[pref+'start'])
  assert ((q.start-q.R1_start>=100)&(q.R1_start-q.R2_start>=100)).all()
  ids=loc.loc[q.native_eval_row]['index'].to_numpy();r1=q.R1_raw_index.to_numpy();r2=q.R2_raw_index.to_numpy()
  x=Y[ids];ref1=norm(np.asarray(raw[r1,:3,:],dtype='f'));ref2=norm(np.asarray(raw[r2,:3,:],dtype='f'))
  assert np.max(abs(x-norm(np.asarray(raw[q.raw_index.to_numpy(),:3,:],dtype='f'))))<2e-6
  r1_native=q.R1_paired_row.to_numpy();r2_native=q.R2_paired_row.to_numpy()
 else:
  # True start_ns determines independence; recorded trial/file/name, WISDM uses person×activity stream.
  record={'AICOS':'name','KU':'file','WISDM':None}[ds];cols=['person','y']+([record] if record else [])
  cand=[]
  for _,g in e.groupby(cols):
   g=g.sort_values('start_ns');tt=g.start_ns.to_numpy();ii=g.index.to_numpy()
   for a in range(len(g)):
    r=np.searchsorted(tt,tt[a]-2_000_000_000,side='right')-1
    s=np.searchsorted(tt,tt[r]-2_000_000_000,side='right')-1 if r>=0 else -1
    if s>=0:cand.append((ii[a],ii[r],ii[s]))
  c=pd.DataFrame(cand,columns=['query','R1','R2'])
  if c.empty:return None
  c['person']=e.loc[c['query'],'person'].to_numpy();c['y']=e.loc[c['query'],'y'].to_numpy();c['sort']=[rank('freqv1',ds,h,e.loc[i,'manifest_row']) for i in c['query']];c=c.sort_values('sort').groupby(['person','y']).head(4).sort_values('query');ids,r1,r2=[c[s].to_numpy() for s in ['query','R1','R2']]
 if ds!='MOT':
  x,ref1,ref2=Y[ids],Y[r1],Y[r2];r1_native=e.loc[r1,'manifest_row'].to_numpy();r2_native=e.loc[r2,'manifest_row'].to_numpy()
 p=np.fft.rfft(ref2-x,norm='ortho')
 deltas=np.stack([np.fft.irfft(p*np.isin(np.arange(51),b)[None,None,:],n=100,norm='ortho') for b in BANDS],1)
 full=np.stack([rms(norm(x+deltas[:,j])-x) for j in range(4)],1);target=.8*full.min(1);eligible=target>1e-6
 c=np.zeros_like(full);variants=[];scales=[];un=[];feasible=[]
 td=whole_desc(X[t.index]);yr=e.loc[ids,'y'].to_numpy();yt=t.y.to_numpy()
 for j in range(4):
  lo=np.zeros(len(x));hi=np.ones(len(x))
  for _ in range(30):
   a=(lo+hi)/2;v=norm(x+a[:,None,None]*deltas[:,j]);m=rms(v-x);lo=np.where(m<target,a,lo);hi=np.where(m>=target,a,hi)
  a=(lo+hi)/2;raw=x+a[:,None,None]*deltas[:,j];v=norm(raw);s=np.sqrt(np.mean(raw*raw,axis=(1,2),keepdims=True));variants.append(v.astype('f'));scales.append((x/s).astype('f'));un.append(raw.astype('f'));c[:,j]=rms(v-x)
  w=whole_desc(v);l=np.stack([np.quantile(td[yt==i],.01,axis=0) for i in yr]);u=np.stack([np.quantile(td[yt==i],.99,axis=0) for i in yr]);feasible.append(((w>=l-1e-9)&(w<=u+1e-9)).all(1))
 assert np.max(abs(c[eligible]-target[eligible,None]))<1e-6 if eligible.any() else True
 return ids,r1_native,r2_native,x,ref1,ref2,variants,scales,un,target,c,eligible,np.stack(feasible,1)
def frequency(ds,h,read,lane,t,e,X,Y,qhash,dhash):
 out=HERE/'frequency';out.mkdir(exist_ok=True)
 p=prepare_freq(ds,h,e,t,X,Y)
 if p is None:print('no legal references',ds,h);return
 ids,r1,r2,x,ref1,ref2,variants,scales,un,target,c,eligible,feasible=p
 eq=e.loc[ids].reset_index();y=eq.y.to_numpy();rv=np.array(RIV[ds])[y];qi=e.index.get_indexer(ids)
 pd.DataFrame(dict(ds=ds,h=h,person=eq.person,y=y,native=eq.manifest_row,ref1=r1,ref2=r2,reference_id_type='paired_train_row' if ds=='MOT' else 'native_eval_row',dose=target,eligible=eligible,all_bands_in_empirical_envelope=feasible.all(1))).to_csv(out/f'{ds}_V{h}_reference.csv',index=False)
 for sd in (24101,24102):
  tag=f'{ds}_{lane}_s{sd}';done=out/(tag+'.audit.csv')
  if done.exists():continue
  rows=[];audit=[]
  for arm in ARMS:
   st,old,hsh=model(read,tag,arm,ds,h,sd,qhash,dhash);_,Z,err=replay(st,x,old[qi]);m=Z[np.arange(len(y)),y]-Z[np.arange(len(y)),rv];base=margin(st,ref1,y,rv);delta=m-base
   qx=x[:8];qy=y[:8];qr=rv[:8];g=net(qx,st,True,qy,qr)[2];rng=np.random.default_rng(48319);v=rng.normal(size=qx.shape).astype('f');v/=np.linalg.norm(v.reshape(len(v),-1),axis=1)[:,None,None];eps=1e-3;fd=(margin(st,qx+eps*v,qy,qr)-margin(st,qx-eps*v,qy,qr))/(2*eps);an=(g*v).sum((1,2));gerr=float(np.median(abs(fd-an)));assert gerr<.03,(tag,arm,gerr)
   co=ig(st,x,ref1,y,rv,32);tol=np.maximum(.02,.05*abs(delta));fail=abs(co.sum(1)-delta)>tol;used=np.full(len(x),32)
   for n in [128,256]:
    if fail.any():
     ix=np.flatnonzero(fail);co[ix]=ig(st,x[ix],ref1[ix],y[ix],rv[ix],n);used[ix]=n;fail=abs(co.sum(1)-delta)>tol
   dist=np.stack([m-margin(st,v,y,rv) for v in variants],1);scale=np.stack([m-margin(st,v,y,rv) for v in scales],1);unscaled=np.stack([m-margin(st,v,y,rv) for v in un],1)
   for b in range(4):
    for i in range(len(x)):
     rows.append(dict(ds=ds,h=h,seed=sd,arm=arm,person=int(eq.person[i]),y=int(y[i]),native=int(eq.manifest_row[i]),band=b,ig=float(co[i,b]),ig_fraction=float(co[i,b]/max(abs(co[i]).sum(),1e-12)),margin_drop=float(dist[i,b]),scale_only_drop=float(scale[i,b]),unrenormalized_drop=float(unscaled[i,b]),dose=float(c[i,b]),eligible=bool(eligible[i]),empirical_gate=bool(feasible[i,b]),all_empirical_gates=bool(feasible[i].all()),ig_closed=bool(not fail[i]),quadrature=int(used[i]),completeness_error=float(abs(co[i].sum()-delta[i]))))
   audit.append(dict(ds=ds,h=h,seed=sd,arm=arm,queries=len(x),eligible=int(eligible.sum()),all_empirical_gate=int(feasible.all(1).sum()),ig_closed=int((~fail).sum()),gradient_fd_median_abs_error=gerr,max_logit_error=err,weights_sha=hsh,query_sha=qhash,train_sha=dhash,max_dose_difference=float(np.max(np.abs(c-target[:,None])))))
  pd.DataFrame(rows).to_csv(out/(tag+'.csv.gz'),index=False);pd.DataFrame(audit).to_csv(done,index=False);print('FREQ',tag,'models',len(audit),'queries',len(x),'closed',sum(a['ig_closed'] for a in audit),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['concept','frequency']);p.add_argument('ds',nargs='+');a=p.parse_args()
 # derivative self-check on deterministic synthetic inputs, by finite differences away from non-differentiable kink; validated separately on actual reference path.
 for ds in a.ds:
  for h in (1,2,3):
   globals()[a.mode](ds,h,*load(ds,h))
