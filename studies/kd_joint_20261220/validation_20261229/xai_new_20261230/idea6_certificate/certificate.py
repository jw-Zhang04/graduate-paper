import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import hashlib as hl,json,zipfile,io,itertools,sys
import pandas as pd,numpy as np
from np_student import read_state,forward
here=Path(__file__).resolve().parent
root=Path(os.getenv('HAR_ROOT',here.parent)); norm=Path(os.getenv('HAR06_ROOT',root/'natural_boundary_20261230'))
arms='LS10 P3 M3 S3 P6 M6 S6'.split(); tau=1e-7
sha=lambda b:hl.sha256(b).hexdigest()
def ah(x):return sha(np.ascontiguousarray(x).tobytes())
def rank(ds,s,r):return sha(f'cert6v1|{ds}|{s}|{r}'.encode())
def pick(ds,s,df,cap):
 return df.assign(rank=[rank(ds,s,i) for i in df.manifest_row]).sort_values('rank').groupby(['person','y']).head(cap).sort_index().index.to_numpy()
def cert(d,lo,B,rnd):
 # d[j,k], lo[j,k] jointly attainable signed contributions; each free channel separately.
 lm=np.minimum(d,lo); base=B+lm.sum(1);g=d-lm; full=base+g.sum(1);m,C=g.shape
 if min(full)<=tau:return dict(cert=0,margin=min(full))
 curve=base[:,None]+np.cumsum(np.sort(g,axis=1)[:,::-1],axis=1);exact=np.where(base>tau,0,np.argmax(curve>tau,axis=1)+1); R=[];lb=base.copy();tgt=tau+1e-13
 while min(lb)<=tau:
  gain=np.minimum(g,np.maximum(0,tgt-lb[:,None])).sum(0);gain[R]=-np.inf;k=int(np.argmax(gain));assert gain[k]>0;R.append(k);lb+=g[:,k]
 for k in reversed(R.copy()):
  if min(lb-g[:,k])>tau:lb-=g[:,k];R.remove(k)
 lb=base+g[:,R].sum(1);assert min(lb)>tau and all(min(lb-g[:,k])<=tau for k in R)
 k=len(R);assert k>=max(exact);rm=rnd[:,:k];rpass=(base[:,None]+g[:,rm].sum(2)).min(0)>tau
 # deletion witness: most vulnerable rival for first kept channel; each free channel has its own donor minimizer.
 drop=R[0] if k else -1;dropv=lb-g[:,drop] if k else lb
 return dict(cert=1,k=k,lower=int(max(exact)),gap=k-int(max(exact)),margin=float(min(full)),cert_margin=float(min(lb)),random_success=float(rpass.mean()),mask=hex(sum(1<<i for i in R)),pair_k='/'.join(map(str,exact)),drop=drop,witness_j=int(dropv.argmin()),witness_margin=float(min(dropv)))
def tests():
 rng=np.random.default_rng(6821)
 for i in range(100):
  J=3;C=7;d=rng.normal(size=(J,C));lo=rng.normal(size=(J,C));B=-d.sum(1)+rng.uniform(.01,3,size=J);lm=np.minimum(d,lo);r=cert(d,lo,B,np.array([rng.permutation(C) for _ in range(32)]));subs=[np.array(ss,int) for k in range(C+1) for ss in itertools.combinations(range(C),k)];L=np.array([B+lm.sum(1)+(d-lm)[:,ss].sum(1) for ss in subs]);ns=np.array(list(map(len,subs)));truth=[min(ns[L[:,j]>tau]) for j in range(J)];assert list(map(int,r['pair_k'].split('/')))==truth and r['lower']<=ns[(L>tau).all(1)].min()<=r['k']
def run(ds):
 z=zipfile.ZipFile(root/(('HAR07' if ds in ('KU','MOT') else 'HAR17')+'_full.zip'));pr=z.namelist()[0].split('/')[0]+'/';read=lambda n:z.read(pr+n)
 source=norm/'deliverable/06_static_recipient_probe/source';r=json.loads((source/f'{ds}_receipt.json').read_bytes());td,ed=[pd.read_csv(source/f'{ds}_{s}_source_rows.csv.gz') for s in ('train','eval')];X,Y=[np.load(norm/f'work/static_probe/{ds}_{s}.npy',mmap_mode='r') for s in ('t','e')];assert ah(X)==r['train_sha256'] and ah(Y)==r['eval_sha256'] and set(td.fold)==set(ed.fold)=={1,2,3}
 assert td.manifest_row.is_unique and ed.manifest_row.is_unique
 for h in (1,2,3):
  lane='T'+''.join(str(a) for a in (1,2,3) if a!=h)+'_V'+str(h);T=td[td.fold!=h];E=ed[ed.fold==h];md=pd.read_csv(io.BytesIO(read(f'metadata/{ds}_V{h}_query.csv')));mt=pd.read_csv(io.BytesIO(read(f'metadata/{ds}_{lane[:3]}_train.csv')))
  for a,b in [('person','person'),('y','y'),('native_eval_row','manifest_row'),('paired_row','paired_row')]:np.testing.assert_array_equal(md[a],E[b])
  np.testing.assert_array_equal(md.source_fold,h);np.testing.assert_array_equal(mt[['person','y','fold']],T[['person','y','fold']]);assert not set(T.person)&set(E.person)
  nd=pick(ds,'d',T,8);nq=pick(ds,'q',E,4);qi=E.index.get_indexer(nq);qt=ed.loc[nq];xq,xd=Y[nq],X[nd]
  qhash=ah(Y[E.index]);dhash=ah(X[T.index])
  if ds=='MOT':
   exact=np.load(norm/f'work/pms/inputs/MOT_V{h}_query.npy');assert ah(exact)==qhash
  random=np.stack([np.random.default_rng(int(rank(ds,'random',n)[:16],16)).random((32,64)).argsort(1) for n in qt.manifest_row])
  out=here/'cells';out.mkdir(exist_ok=True)
  for sd in (24101,24102):
   tag=f'{ds}_{lane}_s{sd}';prov=json.loads(read(f'metadata/{tag}_provenance.json'));m=prov['source_metadata'];assert qhash==m['query_norm_sha256'] and dhash==m['train_norm_sha256'];assert set(T.person)==set(prov['fit_ids']) and set(E.person)==set(prov['validation_ids'])
   if (out/(tag+'.audit.csv')).exists():continue
   rows=[];aud=[]
   for arm in arms:
    ep=f'endpoints/{tag}/{arm}';pt=read(ep+'.pt');zz=read(ep+'.npy');rr=json.loads(read(ep+'.json'));assert sha(pt)==rr['pt_sha256'] and sha(zz)==rr['logits_sha256'] and rr['input_hash']==qhash
    lab=read_state(pt);assert lab['outer_h_excluded']==0 and lab['width']==2 and lab['ds']==ds and lab['seed']==sd and lab['source_validation']==h and lab['arm']==arm
    st=lab['state_dict'];H,logit=forward(np.concatenate((xd,xq)),st);D,V=np.split(H.astype('d').reshape(-1,2,64),[len(xd)]);Z=logit[len(xd):];original=np.load(io.BytesIO(zz))[qi];err=float(np.max(abs(Z-original)));assert err<2e-4 and np.array_equal(Z.argmax(1),original.argmax(1)),(tag,arm,err);assert np.all(H[:,:64]>=0) and np.max(H[:,:64]-H[:,64:])<1e-6
    W=st['head.weight'].astype('d').reshape(-1,2,64);b=st['head.bias'].astype('d');K=len(W);scores=np.einsum('vtk,ctk->vc',V,W)+b;np.testing.assert_array_equal(scores.argmax(1),original.argmax(1));args=scores.argmax(1)
    lookup={}
    for c in np.unique(args):
     j=np.where(np.arange(K)!=c)[0];delta=W[c]-W[j];lo=np.einsum('ntk,jtk->njk',D,delta).min(0);lookup[c]=(j,delta,lo,b[c]-b[j])
    for i,(c,(idx,e)) in enumerate(zip(args,qt.iterrows())):
     j,delta,lo,B=lookup[c];d=np.einsum('tk,jtk->jk',V[i],delta);s=cert(d,lo,B,random[i]);s['witness_rival']=int(j[s.pop('witness_j')]) if s.get('cert') else -1
     rows.append(dict(ds=ds,h=h,seed=sd,arm=arm,person=int(e.person),native=int(e.manifest_row),y=int(e.y),pred=int(c),correct=int(e.y==c),**s))
    aud.append(dict(ds=ds,h=h,seed=sd,arm=arm,donors=len(nd),queries=len(nq),fit_people=T.person.nunique(),query_people=E.person.nunique(),weights_sha=rr['pt_sha256'],eval_sha=qhash,train_sha=dhash,d_ids_sha=ah(td.loc[nd].manifest_row.to_numpy('int64')),q_ids_sha=ah(qt.manifest_row.to_numpy('int64')),maxerr=err))
   pd.DataFrame(rows).to_csv(out/(tag+'.csv.gz'),index=False);pd.DataFrame(aud).to_csv(out/(tag+'.audit.csv'),index=False);print(tag,len(rows),'maxerr',max(a['maxerr'] for a in aud),flush=True)
if __name__=='__main__':
 tests()
 for ds in (sys.argv[1:] or ['AICOS','MOT','WISDM','KU']):run(ds)
