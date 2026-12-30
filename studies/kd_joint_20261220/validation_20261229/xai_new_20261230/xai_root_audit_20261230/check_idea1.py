"""Independent verification of frozen Idea1 certificate counts from original archive logits.
Run from shared root or use --root (archive + result directory must be there).
"""
import argparse, collections, io, json, pathlib, zipfile
import numpy as np, pandas as pd
p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,default=pathlib.Path('.'));p.add_argument('--out',type=pathlib.Path,required=True);ar=p.parse_args()
q=ar.root/'idea1_logits_20261230';w=pd.read_csv(q/'strict_counterexamples.csv');b=pd.read_csv(q/'bias_person_seed.csv');data={}
for name in ['HAR07_full.zip','HAR17_full.zip']:
 with zipfile.ZipFile(ar.root/name) as z:
  assert not z.testzip()
  for n in z.namelist():
   if n.endswith('all_source_validation_logits.npz'):
    a=np.load(io.BytesIO(z.read(n)),allow_pickle=False); lib,_,fold,ss=n.split('/')[-2].split('_');f=int(fold[1:]);seed=int(ss[1:]);data[(lib,f,seed)]={k:a[k] for k in a.files}

def verify(a,z0,z1,lib,f,seed,name):
 u=z0.argmax(1);v=z1.argmax(1);valid=(u!=v)&(np.diff(np.sort(z0,axis=1)[:,-2:],axis=1)[:,0]>1e-4)&(np.diff(np.sort(z1,axis=1)[:,-2:],axis=1)[:,0]>1e-4)
 s=0
 for person in np.unique(a['person']):
  ix=(a['person']==person);ct=collections.Counter(zip(a['y'][ix&valid],u[ix&valid],v[ix&valid]));c=sum(min(n,ct.get((y,r,l),0)) for (y,l,r),n in ct.items() if l<r)
  row=b[(b.library==lib)&(b.fold==f)&(b.person==person)&(b.seed.astype(str)==str(seed))&(b.contrast==name)];assert len(row)==1 and c==int(row.n_bound.iloc[0]);assert len(np.flatnonzero(ix))==int(row.n.iloc[0]);s+=c
 return s
same=0;cross=0
for (lib,f,s),a in data.items():
 for name in ['P3->M3','P6->M6','M3->S3','M6->S6','P3->P6','M3->M6','S3->S6']:
  left,right=name.split('->');same+=verify(a,a[left],a[right],lib,f,s,name)
 if s==24101:
  other=data[(lib,f,24102)];assert all(np.array_equal(a[k],other[k]) for k in ('person','y','native_eval_row','paired_row'))
  for arm in ('P3','M3','S3','P6','M6','S6','LS10'):cross+=verify(a,a[arm],other[arm],lib,f,'24101->24102',arm+' seed change')
assert same+cross==len(w)==int(b.n_bound.sum())
# exact primary aggregation separately from raw counts
bb=b.groupby(['library','person','contrast']).bound_pct.mean().unstack();d=bb['M6->S6']-bb['M3->S3'];means=d.groupby('library').mean();print(means)
v={'same_seed_cross_method_counterexample_pairs':same,'cross_seed_same_arm_counterexample_pairs':cross,'total':len(w),'primary_main3_bound_difference_pp':float(means[['AICOS','MOT','WISDM']].mean()),'endpoint_groups':len(data),'validation':'exact matches every person×contrast×seed row using independent counter aggregation'}
print(v);ar.out.write_text(json.dumps(v,indent=2))
