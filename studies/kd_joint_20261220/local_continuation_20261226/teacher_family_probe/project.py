"""Nested OOF teacher-family projection. No fitting on held participants or new students."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import os,sys,hashlib,json,itertools
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.linalg import helmert
from sklearn.linear_model import Ridge
from scipy.special import softmax
HERE=Path(__file__).resolve().parent;K=HERE.parents[1];MAT=K/'journal_20261226/matched_cnn'
sys.path.insert(0,str(MAT))
import matched as m
OUT=HERE/'outputs';REP=HERE/'replay';FOLDS=range(4);SEEDS=(9101,9102,9103,9201,9202,9203)
H=helmert(6,full=False).T
OLD_SHA='cf83ff978538eb9bb11de1fead99e7c57958d959c7e38dfd9944169563f4a2f8'
N={'UCI':(17,5902,3),'MOT':(24,10709,4)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weights(person,y):
 g=np.unique(np.c_[person,y],axis=0,return_inverse=True)[1];w=1/np.bincount(g)[g];return w/w.mean()
def desc(v):
 a=np.concatenate([v,np.linalg.norm(v,axis=-1,keepdims=True)],axis=-1)
 return np.concatenate([a.mean(1),a.std(1),a.min(1),a.max(1),*np.percentile(a,[25,50,75],axis=1),np.abs(np.diff(a,axis=1)).mean(1)],axis=1)
def phi_features(a):
 a=a.astype(float);mag=np.sqrt(np.square(a).mean((1,2)));assert mag.min()>0
 u=a/mag[:,None,None];f3=np.c_[desc(u),np.log(mag)]
 L=np.log1p(1e4*2*len(u[0])/(len(u[0])-1)*np.maximum(0,1-np.square(u.mean(1)).sum(1)/3))
 lag=np.stack([np.log1p(1e4*np.square(u[:,k:]-u[:,:-k]).sum(2).mean(1)/3) for k in (1,4,12,25)],1)
 uc=u-u.mean(1,keepdims=True);cov=np.einsum('nti,ntj->nij',uc,uc)/u.shape[1];eig=np.linalg.eigvalsh(cov)
 speed=np.linalg.norm(np.diff(u,axis=1),axis=2);spec=np.abs(np.fft.rfft(uc,axis=1))**2
 spec=spec.sum(2)[:,1:];spec/=np.maximum(spec.sum(1,keepdims=True),1e-12)
 bands=np.stack([q.sum(1) for q in np.array_split(spec,4,axis=1)],1)
 phi=np.c_[f3,L,lag,lag-L[:,None],eig,speed.mean(1),speed.std(1),np.percentile(speed,[25,75],axis=1).T,bands]
 assert phi.shape==(len(a),53) and np.isfinite(phi).all()
 return phi
class Proj:
 def __init__(self,x,y,w):
  self.mu=np.average(x,axis=0,weights=w);self.sd=np.sqrt(np.average((x-self.mu)**2,axis=0,weights=w)).clip(1e-6)
  rng=np.random.default_rng(20261226);d=x.shape[1];self.rff=rng.normal(size=(d,128))/np.sqrt(d);self.bias=rng.uniform(0,2*np.pi,128)
  self.reg=Ridge(alpha=.05*w.sum()).fit(self.expand(x),y,sample_weight=w)
 def expand(self,z):
  x=np.clip((z-self.mu)/self.sd,-6,6);return np.c_[x,x*x/2,np.sqrt(2)*np.cos(x@self.rff+self.bias)]
 def predict(self,x):return self.reg.predict(self.expand(x))
def read_npz(f):
 with np.load(f,allow_pickle=False) as p:return {k:p[k] for k in p.files}
def atomic(p,**d):
 t=p.with_suffix('.partial.npz');assert not p.exists();np.savez_compressed(t,**d);t.replace(p)
def prepare(old):
 all_meta=[];man=[]
 for ds in N:
  d,x,ev=m.dataset(ds,'body');phi=phi_features(x[ev,:,:3]);index=pd.Series(np.arange(len(ev)),index=d.row.to_numpy()[ev])
  assert index.index.is_unique
  byfold={h:ev[d.fold.to_numpy()[ev]==h] for h in FOLDS}
  e=d.iloc[ev]
  assert (e.person.nunique(),len(e))==N[ds][:2]
  for h in FOLDS:
   # Exact original OAID prediction and reference, no rerun of original training.
   v=read_npz(BytesIO(old.read(f'mechanism_method_research/results/{ds}_h{h}_targets.npz')))
   ix=byfold[h];p,y,row=[d.iloc[ix][k].to_numpy() for k in ('person','y','row')]
   for key,value in [('held_rows',row),('held_people',p),('held_y',y)]:np.testing.assert_array_equal(v[key],value)
   P=v['he_proj']@H.T;T=v['he_delta']@H.T;np.testing.assert_allclose(T,v['he_teacher6']-v['he_teacher3'],atol=1e-12)
   all_meta.append(dict(ds=ds,h=h,n=len(ix),train_people=sorted(map(int,set(e.person[e.fold!=h]))),held_people=sorted(map(int,set(p)))))
   old_auc=np.stack([P,T])
   held_rows=index.loc[row].to_numpy()
   for seed in SEEDS:
    path=REP/ds/f'replay_{seed}.npz';meta=json.loads((REP/ds/f'replay_{seed}.json').read_text('utf-8'));assert sha(path)==meta['cache_sha256']
    r=read_npz(path);meta_by={}
    for j in FOLDS:
     for k in ('row','person','y'):np.testing.assert_array_equal(r[f'fold{j}_{k}'],d.iloc[byfold[j]][k].to_numpy())
    train=[j for j in FOLDS if j!=h]
    train_rows=np.concatenate([r[f'fold{j}_row'] for j in train]);train_people=np.concatenate([r[f'fold{j}_person'] for j in train]);train_y=np.concatenate([r[f'fold{j}_y'] for j in train])
    assert set(train_people).isdisjoint(p)
    tr=index.loc[train_rows].to_numpy();w=weights(train_people,train_y)
    diffs={}; held={};q={}
    for fam in ('tree','cnn'):
     diffs[fam]=np.concatenate([r[f'h{j}_j{h}_{fam}6']-r[f'h{j}_j{h}_{fam}3'] for j in train])
     q[fam]=[np.mean([r[f'h{h}_j{j}_{fam}{axis}'] for j in train],axis=0) for axis in (3,6)]
     held[fam]=q[fam][1]-q[fam][0]
    # Same ridge, same feature normalization; target 5D orthonormal basis for zero-sum probability differences.
    Y=np.concatenate([diffs[fam]@H for fam in ('tree','cnn')],axis=1)
    reg=Proj(phi[tr],Y,w);mhat=reg.predict(phi[held_rows])
    pt=mhat[:,:5]@H.T;pc=mhat[:,5:]@H.T
    en={a:np.sqrt(np.average(np.square(t).sum(1),weights=w)) for a,t in diffs.items()}
    assert min(en.values())>0
    # Training-only target RMS equalization: fixed teacher target shape; no held labels/bias adjustment.
    tree_to_cnn_matched=pt*(en['cnn']/en['tree']);cnn_to_tree_matched=pc*(en['tree']/en['cnn'])
    tag=f'{seed}_{h}';old_file=m.CACHE/f'{ds}_body'/f'test_{tag}.npz';old_main=read_npz(old_file)
    mimic_file=m.CACHE/f'{ds}_mimic'/f'test_{tag}.npz';mimic=read_npz(mimic_file)
    cap_file=m.CACHE/f'{ds}_capacity'/f'test_{tag}.npz';cap=read_npz(cap_file)
    for file in (old_main,mimic,cap):
     for key,arr in [('row',row),('person',p),('y',y)]:np.testing.assert_array_equal(file[key],arr)
     for arm,ref in [('Tcnn3',q['cnn'][0]),('Tcnn6',q['cnn'][1])]:np.testing.assert_allclose(file[arm],ref,rtol=0,atol=2e-6)
    ls=old_main['ls'].argmax(1)
    preds=dict(tree_proj=pt,cnn_proj=pc,tree_proj_matched=tree_to_cnn_matched,cnn_proj_matched=cnn_to_tree_matched,oaid_proj=P,oaid_teacher=T,
               tree_raw_matched=held['tree']*(en['cnn']/en['tree']),ls=ls,tree_delta=held['tree'],cnn_delta=held['cnn'],
               cnn3=q['cnn'][0].argmax(1),cnn6=q['cnn'][1].argmax(1),tree3=q['tree'][0].argmax(1),tree6=q['tree'][1].argmax(1))
    for arm,folder in [('s3',mimic),('sd',cap),('s6',mimic)]:
     preds[f'mimic_{arm}']=softmax(folder[arm+'t6'].astype(float),axis=1)-softmax(folder[arm+'t3'].astype(float),axis=1)
    if ds=='MOT':preds['trial']=d.iloc[ix].trial.to_numpy();preds['start']=d.iloc[ix].start.to_numpy()
    file=OUT/f'{ds}_h{h}_s{seed}_signals.npz';atomic(file,row=row,person=p,y=y,**preds)
    man.append(dict(ds=ds,h=h,seed=seed,train_rms_tree=en['tree'],train_rms_cnn=en['cnn'],
                    source_ratio=en['cnn']/en['tree'],signal_sha256=sha(file),replay_sha256=sha(path),body_sha256=sha(old_file),mimic_sha256=sha(mimic_file),cap_sha256=sha(cap_file)))
 print(ds,'finished projections',flush=True)
 pd.DataFrame(man).to_csv(OUT/'input_manifest.csv',index=False)
 (OUT/'split_manifest.json').write_text(json.dumps(all_meta,ensure_ascii=False,indent=2),'utf-8')
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--oaid',required=True,type=Path);a=p.parse_args()
 assert sha(a.oaid)==OLD_SHA
 OUT.mkdir(exist_ok=True);assert not (OUT/'input_manifest.csv').exists()
 with ZipFile(a.oaid) as z:prepare(z)
 print('48 paired nested projections complete',flush=True)
if __name__=='__main__':main()
