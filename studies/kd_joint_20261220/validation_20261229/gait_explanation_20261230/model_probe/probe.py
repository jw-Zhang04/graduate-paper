import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[name]="1"
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from hashlib import sha256
from itertools import combinations
import sys
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
OUT=Path(__file__).resolve().parent
V=OUT.parents[1]; ROOT=V.parent; REPO=ROOT.parents[1]
os.environ["HAR_REPO"]=str(REPO); sys.path[:0]=[str(V/"parallel_20261230/algorithm_pilot"),str(ROOT/"base_ce")]
import paired_prepare as pp
from model import Student
torch.set_num_threads(1)
archive=Path.home()/"Downloads/HAR_Intervention_1f00449d.zip"
focus={"KU":"walk/up","AICOS":"walk/down","MOT":"up/down","WISDM":"walk/stairs"}
people=[];replays=[];hashes={}
def digest_file(path):
 h=sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1024**2),b""):h.update(b)
 return h.hexdigest()
def get(z,p):
 b=z.read("investigation/results/runs/"+p);hashes[p]=sha256(b).hexdigest();return BytesIO(b)
def feats(a,perms):
 a=a.astype("float64");T=a.shape[-1];P=np.c_[a.mean(2),a.max(2)];V=a.std(2);PV=np.c_[P,V]
 def q(b):
  return np.concatenate([np.mean((b[:,:,l:]-b[:,:,:-l])**2,axis=2)/(V**2*(2*T/(T-1))+1e-8) for l in [1,2]],axis=1)
 return {"P":P,"PV":PV,"ordered":np.c_[PV,q(a)],**{"sham"+str(k):np.c_[PV,q(np.take_along_axis(a,t[:,None,:],axis=2))] for k,t in enumerate(perms)}}
def ridge(x,Y,ids,te,person):
 k=Y.max()+1; acts=np.eye(k)[Y[ids]]
 _,enc,n=np.unique(np.c_[person[ids],Y[ids]],axis=0,return_inverse=True,return_counts=True)
 w=1/n[enc];w/=w.sum()
 a=x[ids]; m=w@a; sd=np.sqrt(w@((a-m)**2));sd[sd<1e-7]=1.
 s=(a-m)/sd; targets=w@acts
 L=(s.T*w)@s+.1*np.eye(s.shape[1])
 return ((x[te]-m)/sd)@np.linalg.solve(L,(s.T*w)@(acts-targets))+targets
with ZipFile(archive) as z:
 for ds,target in focus.items():
  print("reading",ds,flush=True)
  d,x=pp.read(ds);y=d.y.to_numpy();p=d.person.to_numpy();f=d.fold.to_numpy()
  assert set(f)=={1,2,3}
  raw=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous();raw/=raw.square().mean((1,2),keepdims=True).sqrt();del x
  labels=pp.LABELS[ds].split();gait=[k for k in ["walk","up","down","stairs"] if k in labels]
  perms=[np.random.default_rng(s).random((len(d),13)).argsort(1) for s in [2026301,2026302]]
  hashes["raw/"+pp.FILES[ds]]=digest_file(pp.DATA/pp.FILES[ds])
  for h in (1,2,3):
   tr=np.flatnonzero(f!=h);te=np.flatnonzero(f==h)
   assert not set(p[tr])&set(p[te])
   meta=np.load(get(z,f"{ds}_{h}.npz"))
   def same(ii):
    return len(ii)==len(te) and np.all(ii>=0) and np.all(ii<len(d)) and np.array_equal(np.sort(ii),te) and np.array_equal(y[ii],meta["y"]) and np.array_equal(p[ii],meta["subject"])
   idx=meta["eval_idx"]; options=[idx,pd.Index(d.row).get_indexer(idx)]
   ok=[i for i in options if same(i)]
   assert ok,(ds,h,idx[:10],te[:10]);te=ok[0];assert all(np.array_equal(te,v) for v in ok)
   for seed in (36101,36102):
    stem=f"{ds}_{h}_{seed}_P3";net=Student("motion",len(labels));net.load_state_dict(torch.load(get(z,stem+".pt"),map_location="cpu",weights_only=True));net.eval()
    with torch.no_grad():
     aa=[];zz=[]
     for u in raw.split(192):
      inp=torch.cat([u,u.norm(dim=1,keepdim=True),F.pad(u.diff(dim=2).norm(dim=1,keepdim=True),(1,0))],dim=1)
      a=net.conv(inp);aa.append(a.numpy());zz.append(net.head(torch.cat([a.mean(2),a.amax(2)],dim=1)).numpy())
     a=np.concatenate(aa);assert a.shape[1:]==(32,13);orig=np.concatenate(zz)[te]
    locked=np.load(get(z,stem+".npz"))["logits"]; e=np.abs(orig-locked).max();flips=(orig.argmax(1)!=locked.argmax(1)).sum()
    assert e<1e-3 and flips==0,(ds,h,seed,e,flips)
    replays.append(dict(ds=ds,h=h,seed=seed,n=len(te),max_abs=e,argmax_flips=flips))
    ff=feats(a,perms);pred={"native":orig,**{m:ridge(v,y,tr,te,p) for m,v in ff.items()}}
    for la,lb in combinations(gait,2):
     i,j=labels.index(la),labels.index(lb);pair=la+"/"+lb
     for person in np.unique(p[te]):
      t=(p[te]==person); ni=(t&(y[te]==i)).sum();nj=(t&(y[te]==j)).sum()
      assert ni and nj
      for m,sc in pred.items():
       for end,out in [("all",sc.argmax(1)),("pair",np.array([i,j])[sc[:,[i,j]].argmax(1)])]:
        rate=lambda k:(out[t&(y[te]==k)]==k).mean()
        people.append(dict(ds=ds,pair=pair,primary=(pair==target),h=h,person=person,seed=seed,method=m,endpoint=end,n_a=ni,n_b=nj,bal_acc=50*(rate(i)+rate(j))))
    del a,aa,ff
  print("verified",ds,flush=True)
hashes["archive"]=digest_file(archive)
for path in [Path(pp.__file__),ROOT/"base_ce/model.py",OUT/"PROTOCOL.md",OUT/"probe.py",ROOT/"mechanism_20261222/projection/boundary/matched/folds.csv",ROOT/"independent_20261222/results/train.csv"]+[ROOT/"selection/results"/s/"train.csv.gz" for s in ("KU","MOT","WISDM")]:
 hashes[path.name if path.parent==OUT else str(path.relative_to(REPO))]=digest_file(path)
pd.DataFrame(list(hashes.items()),columns=["input","sha256"]).to_csv(OUT/"input_hashes.csv",index=False)
pd.DataFrame(replays).to_csv(OUT/"replay.csv",index=False)
R=pd.DataFrame(people);R.to_csv(OUT/"person_results.csv",index=False)
S=R.groupby(["ds","pair","primary","person","endpoint","method"]).bal_acc.mean().unstack("method");S["sham"]=(S.sham0+S.sham1)/2
res=[]
for (ds,pair,primary,end),s in S.groupby(["ds","pair","primary","endpoint"]):
 for base in ["PV","sham"]:
  v=(s["ordered"]-s[base]).to_numpy(); b=np.random.default_rng(2026303).choice(v,(10000,len(v)),replace=True).mean(1);lo,hi=np.quantile(b,[.025,.975])
  res.append(dict(ds=ds,pair=pair,primary=primary,endpoint=end,base=base,n=len(v),native=s.native.mean(),P=s.P.mean(),PV=s.PV.mean(),ordered=s.ordered.mean(),sham=s.sham.mean(),delta=v.mean(),lo=lo,hi=hi,n_positive=(v>0).sum()))
z=pd.DataFrame(res);z.to_csv(OUT/"effects.csv",index=False)
print(z[z.primary&(z.base=="sham")].round(3).to_string(index=False),flush=True)

