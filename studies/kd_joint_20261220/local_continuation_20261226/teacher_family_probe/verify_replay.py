"""Independent actual-input and explicit ordered seed-pair verification."""
from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;K=HERE.parents[1];MAT=K/'journal_20261226/matched_cnn'
sys.path.insert(0,str(MAT));import matched as m
REP=HERE/'replay';OUT=HERE/'outputs';SEEDS=(9101,9102,9103,9201,9202,9203)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(a):
 a=np.ascontiguousarray(a)
 return hashlib.sha256(str(a.shape).encode()+a.dtype.str.encode()+memoryview(a).cast('B')).hexdigest()
def read(p):
 with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def explicit(T,P,y,within):
 energy=0.;error=0.
 # This version deliberately expands distinct pairs of model seeds.
 for a in range(6):
  for b in range(6):
   if a==b:continue
   for c in range(6):
    A,B=T[a,y==c].copy(),T[b,y==c].copy();U,V=P[a,y==c].copy(),P[b,y==c].copy()
    if within:
     A-=A.mean(0);B-=B.mean(0);U-=U.mean(0);V-=V.mean(0)
    energy+=(A*B).sum(1).mean()/180
    error+=((A-U)*(B-V)).sum(1).mean()/180
 return energy,error
def main():
 man=pd.read_csv(OUT/'input_manifest.csv').set_index(['ds','h','seed']);summary=pd.read_csv(OUT/'family_summary.csv')
 proof=[];raw={};narrays=0;nprobs=0
 for ds in ('UCI','MOT'):
  d,x,ev=m.dataset(ds,'body');ids=d.person.to_numpy().astype('<i8');fold=d.fold.to_numpy().astype('<i8');y=d.y.to_numpy().astype('<i8');rows=d.row.to_numpy().astype('<i8')
  raw[ds]=dict(shape=list(x.shape),people=int(len(set(ids))),eval_windows=len(ev),wave_sha256=digest(x.astype('<f4')),row_person_label_fold_sha256=digest(np.c_[rows,ids,y,fold]),evaluation_row_sha256=digest(rows[ev]))
  byperson=[]
  for h in range(4):
   ix=ev[fold[ev]==h];preds=[]
   for s in SEEDS:
    z=read(REP/ds/f'replay_{s}.npz');meta=json.loads((REP/ds/f'replay_{s}.json').read_text('utf-8'));check=man.loc[(ds,h,s)]
    assert sha(REP/ds/f'replay_{s}.npz')==check.replay_sha256==meta['cache_sha256']
    b=m.CACHE/f'{ds}_body'/f'test_{s}_{h}.npz';j=m.CACHE/f'{ds}_mimic'/f'test_{s}_{h}.npz';c=m.CACHE/f'{ds}_capacity'/f'test_{s}_{h}.npz'
    assert (sha(b),sha(j),sha(c))==(check.body_sha256,check.mimic_sha256,check.cap_sha256)
    old=read(b);sigfile=OUT/f'{ds}_h{h}_s{s}_signals.npz';assert sha(sigfile)==check.signal_sha256;new=read(sigfile);preds.append(new)
    for k,expected in [('row',rows[ix]),('person',ids[ix]),('y',y[ix])]:
     for q in (z[f'fold{h}_{k}'],old[k],new[k]):np.testing.assert_array_equal(q,expected)
    for family in ('tree','cnn'):
     for axis in (3,6):
      avg=np.mean([z[f'h{h}_j{k}_{family}{axis}'] for k in range(4) if k!=h],axis=0).astype('f')
      np.testing.assert_array_equal(avg,old[f'T{family}{axis}']);narrays+=1;nprobs+=avg.size
   for who in np.unique(preds[0]['person']):
    use=preds[0]['person']==who;yy=preds[0]['y'][use]
    for name,target,pred in [('CNN_to_CNN','cnn_delta','cnn_proj'),('TREE_to_TREE','tree_delta','tree_proj'),('TREE_to_CNN_energy','cnn_delta','tree_proj_matched')]:
     T=np.stack([v[target][use] for v in preds]);P=np.stack([v[pred][use] for v in preds])
     for within in (False,True):
      en,er=explicit(T,P,yy,within)
      byperson.append(dict(ds=ds,person=int(who),pair=name,component='within' if within else 'all',en=en,er=er))
  q=pd.DataFrame(byperson)
  for (name,part),g in q.groupby(['pair','component']):
   ref=summary.query("ds==@ds and pair==@name and component==@part and weight=='class' and style=='cross' and metric=='gain'")['mean'].iloc[0]
   observed=1-g.er.mean()/g.en.mean();np.testing.assert_allclose(observed,ref,atol=1e-9,rtol=0)
   proof.append(dict(ds=ds,pair=name,component=part,observed=observed,reported=ref,abs_difference=abs(observed-ref)))
 assert narrays==192 and len(proof)==12
 raw['MOT_manifest_sha256']={name:sha(K/'selection/results/MOT'/name) for name in ('train.csv.gz','evaluation.csv.gz')}
 raw['MOT_archive_sha256']=sha(K.parents[1]/'data/MotionSense_A_DeviceMotion.zip')
 raw['original_matched_sha256']=sha(MAT/'matched.py')
 doc=dict(replayed_arrays_bitwise=narrays,original_probability_values_bitwise=nprobs,explicit_pair_checks=proof,raw=raw)
 p=OUT/'verification.json';assert not p.exists();p.write_text(json.dumps(doc,ensure_ascii=False,indent=2),'utf-8')
 print(json.dumps(doc,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
