"""Replay exact matched CNN teachers on each of their two excluded folds. No new students."""
from pathlib import Path
from itertools import combinations
import os,sys,time,hashlib,json
HERE=Path(__file__).resolve().parent
K=HERE.parents[1];MAT=K/'journal_20261226/matched_cnn'
sys.path.insert(0,str(MAT))
import matched as m
import numpy as np,pandas as pd,torch
OUT=HERE/'replay'
FOLDS=range(4);SEEDS=(9101,9102,9103,9201,9202,9203)
PAIRS=list(combinations(FOLDS,2))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_old(ds,s,h):
 p=m.CACHE/f'{ds}_body'/f'test_{s}_{h}.npz'
 with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in ('row','person','y','Tcnn3','Tcnn6','Ttree3','Ttree6')},sha(p)
def cache_validate(r,d,ev,ds,s):
 errors=[];hashes={}
 for h in FOLDS:
  ix=ev[d.fold.to_numpy()[ev]==h]
  tag=f'fold{h}_'
  ref,hashes[str(h)]=load_old(ds,s,h)
  for k in ('row','person','y'):np.testing.assert_array_equal(r[tag+k],ref[k])
  assert np.array_equal(r[tag+'row'],d.iloc[ix].row.to_numpy())
  for kind in ('cnn','tree'):
   for ax in (3,6):
    mats=[]
    for j in FOLDS:
     if h==j:continue
     a,b=sorted((h,j));mats.append(r[f'h{h}_j{j}_{kind}{ax}'])
    avg=np.mean(mats,axis=0).astype('f')
    err=float(np.max(np.abs(avg-ref[f'T{kind}{ax}'])))
    errors.append(dict(ds=ds,seed=s,fold=h,family=kind,axis=ax,max_error=err,exact=bool(np.array_equal(avg,ref[f'T{kind}{ax}']))))
    assert err<=2e-6,(ds,s,h,kind,ax,err, 'replay exceeds registered tolerance')
 return errors,hashes
def simulate(ds, s, d,x,ev,runners,trees,dest):
 start=time.perf_counter()
 # Reproduce original training helper verbatim, with all checkpoint/log destinations redirected here.
 teachers=m.teacher_pairs(d,x,ev,s,runners,dest)
 records={}
 for h in FOLDS:
  ix=ev[d.fold.to_numpy()[ev]==h]
  hdata=d.iloc[ix];raw=x[ix];norm,mag=m.signals(raw);xx=m.inputs(norm)
  feats=m.tree_features(raw)
  for key in ('row','person','y'):records[f'fold{h}_{key}']=hdata[key].to_numpy()
  for j in FOLDS:
   if h==j:continue
   pair=tuple(sorted((h,j)));fit=~d.fold.isin(pair).to_numpy()
   assert set(d.person[fit]).isdisjoint(hdata.person)
   for axes,width in [(3,33),(6,65)]:
    net,mu,sd=teachers[pair,axes]
    ze=torch.as_tensor((np.log(mag)-mu)/sd,dtype=torch.float32,device='cuda')
    p=torch.from_numpy(m.predict(net,xx,ze)).softmax(1).numpy()
    q=m.soften(p);assert np.isfinite(q).all() and np.max(abs(q.sum(1)-1))<1e-10
    records[f'h{h}_j{j}_cnn{axes}']=q
    p=trees[pair,axes].predict_proba(feats[:,:width]).astype('f')
    records[f'h{h}_j{j}_tree{axes}']=m.soften(p)
 del teachers
 audit,hashes=cache_validate(records,d,ev,ds,s)
 path=dest/f'replay_{s}.npz';tmp=path.with_suffix('.partial.npz')
 assert not path.exists();np.savez_compressed(tmp,**records);tmp.replace(path)
 meta=dict(ds=ds,seed=s,source=sha(MAT/'matched.py'),cache_sha256=sha(path),old_predictions=hashes,audit=audit,seconds=round(time.perf_counter()-start,2),torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
 p=dest/f'replay_{s}.json';assert not p.exists();p.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
 print(ds,s,'replay complete',meta['seconds'],'max cache difference',max(x['max_error'] for x in audit),flush=True)
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 OUT.mkdir(exist_ok=True)
 print('Runtime',torch.__version__,torch.cuda.get_device_name(),np.__version__,pd.__version__,flush=True)
 with torch.cuda.stream(torch.cuda.Stream()):
  for ds in ('UCI','MOT'):
   dest=OUT/ds;dest.mkdir(exist_ok=True);d,x,ev=m.dataset(ds,'body')
   trees=m.forests(d,x);runners={a:m.Runner(a,x.shape[1]) for a in (3,6)}
   for s in SEEDS:
    out=dest/f'replay_{s}.npz';meta=dest/f'replay_{s}.json'
    if out.exists() or meta.exists():
     assert out.exists() and meta.exists()
     with np.load(out,allow_pickle=False) as f:rec={k:f[k] for k in f.files}
     v=json.loads(meta.read_text('utf-8'));assert sha(out)==v['cache_sha256'] and v['source']==sha(MAT/'matched.py')
     cache_validate(rec,d,ev,ds,s);print('verified existing',ds,s,flush=True);continue
    simulate(ds,s,d,x,ev,runners,trees,dest)
if __name__=='__main__':main()
