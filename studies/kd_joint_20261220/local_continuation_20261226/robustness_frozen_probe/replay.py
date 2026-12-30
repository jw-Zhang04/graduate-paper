#!/usr/bin/env python3
"""Frozen CPU-only robustness inference. Read exact body-acceleration rows only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
import argparse, hashlib, io, json, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from numpy.core.multiarray import scalar
HERE=Path(__file__).resolve().parent
K=HERE.parents[1]
ROOT=K.parents[1]
DATA=ROOT/'data'
OUT=HERE/'outputs'
ARCHIVE=next((Path.home()/'Downloads').glob('HAR_OAID*480*zip'))
EXPECTED_ARCHIVE='cf83ff978538eb9bb11de1fead99e7c57958d959c7e38dfd9944169563f4a2f8'
PREFIX='mechanism_method_research/'
SEEDS=(9101,9102,9103,9201,9202,9203)
GROUPS=((7,23,8,14,1),(6,22,27,21),(11,16,17,15),(19,25,26,5))
ARMS=('CE','LS10','KD6','DoseKD3','DoseKD6','AuxRaw','OAID','AuxShuffle','AuxPhysics','Aux3')
STATES=[(0,'none',0)]+[(angle,axis,direction) for angle in (20,35) for axis in 'xyz' for direction in (-1,1)]
def sha(x):
    if isinstance(x,Path):
        with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    return hashlib.sha256(x).hexdigest()
def hasha(x):return sha(np.ascontiguousarray(x).tobytes())
def write_json(path,x):
    with path.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,default=lambda v:v.item())
def write_npz(path,**d):
    assert not path.exists()
    with path.open('xb') as f:np.savez_compressed(f,**d)
def dataset(ds,z):
    hashes={}
    if ds=='UCI':
        src=DATA/'UCI HAR Dataset/train'
        fmap={p:h for h,g in enumerate(GROUPS) for p in g}
        # Subject IDs only form the selected mask. No other non-selected signals/labels are parsed.
        person0=np.loadtxt(src/'subject_train.txt',dtype=int);keep=np.isin(person0,list(fmap))
        def selected(rel,dt):
            path=src/rel
            with path.open('rb') as f:
                return np.loadtxt((r for i,r in enumerate(f) if keep[i]),dtype=dt)
        p=person0[keep];row=np.flatnonzero(keep);y=selected('y_train.txt',int)-1;fold=np.array([fmap[q] for q in p])
        raw=np.stack([selected(f'Inertial Signals/body_acc_{c}_train.txt','f') for c in 'xyz'],2)
        assert set(p)==set(fmap) and len(person0)==7352 and raw.shape==(5902,128,3)
    elif ds=='MOT':
        src=K/'selection/results/MOT'
        for name,expected in [('train.csv.gz','277909deab6eacccaa222a069473782587bfa145b439305784006a6c1e9e3d83'),('evaluation.csv.gz','62ea4974a0c6497a1c6b1931847d6c7c476542a4491a1bb337595eca5803db5a')]:
            a=(src/name).read_bytes();assert sha(a)==expected==sha(z.read(PREFIX+'inputs/'+name))
            hashes[name]=sha(a)
        d=pd.read_csv(src/'train.csv.gz');e=pd.read_csv(src/'evaluation.csv.gz')
        ix=e.paired_row.to_numpy();cols=['person','fold','y','trial','start']
        pd.testing.assert_frame_equal(d.iloc[ix][cols].reset_index(drop=True),e[cols])
        assert len(np.unique(ix))==10709 and d.person.nunique()==24 and len(d)==13952
        assert e.groupby(['person','y','trial']).start.diff().dropna().ge(100).all()
        row=np.sort(ix);selected=d.iloc[row].reset_index(drop=True)
        p=selected.person.to_numpy();y=selected.y.to_numpy();fold=selected.fold.to_numpy()
        qsrc=DATA/'MotionSense_A_DeviceMotion.zip'
        hashes['MotionSense_A_DeviceMotion.zip']=sha(qsrc)
        assert hashes['MotionSense_A_DeviceMotion.zip']=='bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285'
        raw=np.empty((len(row),100,3),'f');actions=('dws','ups','wlk','jog','std','sit')
        with zipfile.ZipFile(qsrc) as f:
            for (who,c,t),ids in selected.groupby(['person','y','trial']).indices.items():
                names=['userAcceleration.'+a for a in 'xyz']
                data=pd.read_csv(f.open(f'A_DeviceMotion_data/{actions[c]}_{t}/sub_{who}.csv'),usecols=names)
                starts=selected.start.to_numpy()[ids,None]+np.arange(100)
                assert starts.max()<len(data)
                raw[ids]=data[names].to_numpy()[starts]
        assert raw.shape==(10709,100,3) and len(np.unique(p))==24
    else:raise ValueError(ds)
    assert np.isfinite(raw).all() and (rms(raw)>0).all()
    for u in np.unique(p):assert len(np.unique(fold[p==u]))==1 and set(y[p==u])==set(range(6))
    hashes.update(dict(acceleration_sha256=hasha(raw),row_person_label_fold_sha256=hasha(np.c_[row,p,y,fold].astype('<i8')),windows=len(row),people=np.unique(p).tolist()))
    return raw,row,p,y,fold,hashes
def rms(raw):return np.sqrt(np.square(raw,dtype=np.float64).mean((1,2)))
class Deploy(nn.Module):
    """Exactly the original deploy_replay structure without training-only head."""
    def __init__(self):
        super().__init__();layers=[]
        for i,(a,b) in enumerate(zip((5,16,24),(16,24,32))):
            k=7 if i==0 else 5
            layers.extend([nn.Conv1d(a,b,k,2,k//2,bias=False),nn.BatchNorm1d(b),nn.ReLU()])
        self.conv=nn.Sequential(*layers);self.head=nn.Linear(64,6);self.za=nn.Parameter(torch.zeros(6))
    def forward(self,a,z):
        q=self.conv(a);h=torch.cat((q.mean(2),q.amax(2)),1)
        return self.head(h)+z*self.za
def load_states(z,name):
    entry=PREFIX+'results/'+name+'_states.pt';data=z.read(entry)
    # Restrict deserialization to tensors and the NumPy scalar types used for source RMS stats.
    with torch.serialization.safe_globals([scalar,(scalar,'numpy._core.multiarray.scalar'),np.dtype,type(np.dtype('float64'))]):
        v=torch.load(io.BytesIO(data),weights_only=True,map_location='cpu')
    assert set(v)=={'states','mean','sd','architecture'} and tuple(v['states'])==ARMS
    assert np.isfinite(v['mean']) and np.isfinite(v['sd']) and v['sd']>0
    n=Deploy()
    assert sum(q.numel() for q in n.parameters())==6860 and all(q.device.type=='cpu' for q in n.parameters())
    return v,sha(data)
def normalize(raw):
    m=rms(raw)
    x=torch.from_numpy((raw/m[:,None,None]).transpose(0,2,1).copy()).float()
    d=F.pad(x.diff(dim=2).norm(dim=1,keepdim=True),(1,0))
    return torch.cat([x,x.norm(dim=1,keepdim=True),d],1).contiguous(),np.log(m)
def rotate(raw,state):
    angle,axis,sign=state
    if not angle:return raw
    a=np.zeros(3);a['xyz'.index(axis)]=1
    t=np.deg2rad(angle*sign);c=np.cos(t);s=np.sin(t)
    cross=np.array([[0.,-a[2],a[1]],[a[2],0.,-a[0]],[-a[1],a[0],0.]])
    R=c*np.eye(3)+s*cross+(1-c)*a[:,None]*a[None,:]
    np.testing.assert_allclose(R@R.T,np.eye(3),rtol=0,atol=1e-12);assert abs(np.linalg.det(R)-1)<1e-12
    return (raw@R.T).astype('f')
def physical_integrity(raw,new):
    old=raw.astype('d');new=new.astype('d')
    errs={}
    errs['rel_rms_error']=float(np.max(abs(rms(new)-rms(old))/rms(old)))
    mag=lambda a:np.linalg.norm(a,axis=2)
    errs['rel_norm_max_to_window_peak']=float(np.max(np.max(abs(mag(new)-mag(old)),1)/mag(old).max(1)))
    d0=mag(np.diff(old,axis=1));d1=mag(np.diff(new,axis=1))
    # Difference roundoff bound scaled by original acceleration, not arbitrarily tiny derivatives.
    errs['rel_diff_max_to_window_peak']=float(np.max(np.max(abs(d1-d0),1)/mag(old).max(1)))
    assert max(errs.values())<1e-6,errs
    return errs
@torch.inference_mode()
def predict(net,x,lgr,source):
    z=torch.from_numpy(((lgr-source['mean'])/source['sd']).astype('f')[:,None])
    q=torch.cat([net(a,b) for a,b in zip(x.split(512),z.split(512))]).numpy()
    assert np.isfinite(q).all()
    return q
def metadata(z,name):
    r=z.read(PREFIX+'results/'+name+'.npz')
    meta=json.loads(z.read(PREFIX+'results/'+name+'_done.json'))
    assert meta['predict_sha']==sha(r) and meta['steps']==600 and tuple(meta['arms'])==ARMS
    return np.load(io.BytesIO(r),allow_pickle=False),sha(r)
def clean(z):
    audit=[];hashes={}
    for ds in ('UCI','MOT'):
        raw,row,p,y,fold,hashes[ds]=dataset(ds,z)
        for h in range(4):
            ix=fold==h;x,lg=normalize(raw[ix])
            for seed in SEEDS:
                name=f'{ds}_h{h}_s{seed}'
                v,state_hash=load_states(z,name);pred,ref_hash=metadata(z,name)
                for k,a in [('row',row),('y',y),('person',p),('fold',fold)]:np.testing.assert_array_equal(pred[k],a[ix])
                net=Deploy().eval();pp=np.empty((len(ARMS),ix.sum()),dtype=np.uint8)
                for i,arm in enumerate(ARMS):
                    net.load_state_dict(v['states'][arm],strict=True);q=predict(net,x,lg,v)
                    ref=pred[arm];delta=float(abs(q-ref).max())
                    yhat=q.argmax(1);yr=ref.argmax(1);disagree=yhat!=yr
                    gap=-np.diff(np.sort(ref,axis=1)[:,-2:],axis=1)[:,0] # absolute top1-top2
                    gap=np.abs(gap)
                    assert delta<=1e-4,(name,arm,delta)
                    assert (gap[disagree]<=2e-4).all(),(name,arm,gap[disagree])
                    pp[i]=yhat
                    audit.append(dict(ds=ds,fold=h,seed=seed,arm=arm,n=len(yhat),max_abs_logit_error=delta,argmax_disagree=int(disagree.sum()),bitwise=bool(np.array_equal(q,ref)),max_disagree_margin=float(gap[disagree].max(initial=0)),state_sha256=state_hash,reference_sha256=ref_hash))
                write_npz(OUT/'clean'/f'{name}.npz',row=row[ix],person=p[ix],y=y[ix],fold=fold[ix],pred=pp)
                pred.close()
                print('clean',name,'max',max(a['max_abs_logit_error'] for a in audit[-len(ARMS):]),'disagree',sum(a['argmax_disagree'] for a in audit[-len(ARMS):]),flush=True)
    assert len(audit)==480
    df=pd.DataFrame(audit);assert df.argmax_disagree.sum()/df.n.sum()<=.0001
    df.to_csv(OUT/'clean_audit.csv',index=False)
    write_json(OUT/'clean_verified.json',dict(models=len(audit),max_abs_logit=float(df.max_abs_logit_error.max()),argmax_disagree=int(df.argmax_disagree.sum()),total_window_model=int(df.n.sum()),sources=hashes,archive_sha256=EXPECTED_ARCHIVE,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,protocol_sha256=sha(HERE/'01_FROZEN_PROTOCOL.md'),runtime='cpu only; 2 threads'))
def perturb(z):
    verified=json.loads((OUT/'clean_verified.json').read_text('utf-8'));assert verified['models']==480
    checks=[];entries=[]
    for ds in ('UCI','MOT'):
        raw,row,p,y,fold,hashes=dataset(ds,z)
        assert hashes==verified['sources'][ds]
        for h in range(4):
            ix=fold==h;ac=raw[ix];x=[]
            for state in STATES[1:]:
                new=rotate(ac,state);err=physical_integrity(ac,new)
                checks.append(dict(ds=ds,fold=h,angle=state[0],axis=state[1],sign=state[2],**err))
                x.append(normalize(new))
            for seed in SEEDS:
                t=time.perf_counter();name=f'{ds}_h{h}_s{seed}'
                v,sh=load_states(z,name);net=Deploy().eval()
                with np.load(OUT/'clean'/f'{name}.npz',allow_pickle=False) as ref:
                    for k,a in [('row',row),('y',y),('person',p),('fold',fold)]:np.testing.assert_array_equal(ref[k],a[ix])
                    pp=np.empty((len(ARMS),len(STATES),ix.sum()),dtype=np.uint8);pp[:,0]=ref['pred']
                logithash={}
                for i,arm in enumerate(ARMS):
                    net.load_state_dict(v['states'][arm],strict=True)
                    qhash=[]
                    for j,(w,lg) in enumerate(x,1):
                        pred=predict(net,w,lg,v);pp[i,j]=pred.argmax(1);qhash.append(hasha(pred))
                    logithash[arm]=qhash
                path=OUT/'rotated'/f'{name}.npz'
                write_npz(path,row=row[ix],person=p[ix],y=y[ix],fold=fold[ix],pred=pp,angle=np.array([s[0] for s in STATES]),axis=np.array([s[1] for s in STATES]),sign=np.array([s[2] for s in STATES]),arms=np.array(ARMS))
                entries.append(dict(ds=ds,fold=h,seed=seed,npz_sha256=sha(path),state_sha256=sh,rotated_logits_sha256=logithash,seconds=round(time.perf_counter()-t,2)))
                print('rotated',name,entries[-1]['seconds'],'seconds',flush=True)
    assert len(checks)==96 and len(entries)==48
    pd.DataFrame(checks).to_csv(OUT/'physical_integrity.csv',index=False)
    write_json(OUT/'rotated_verified.json',dict(entries=entries,scenarios=STATES,models=480,clean_sha256=sha(OUT/'clean_verified.json')))
def main():
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['clean','rotate']);args=a.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    assert sha(ARCHIVE)==EXPECTED_ARCHIVE
    OUT.mkdir(exist_ok=True);(OUT/'clean').mkdir(exist_ok=True);(OUT/'rotated').mkdir(exist_ok=True)
    print('Archive',ARCHIVE,'runtime',torch.__version__,np.__version__,'2 CPU threads',flush=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        (clean if args.phase=='clean' else perturb)(z)
if __name__=='__main__':main()

