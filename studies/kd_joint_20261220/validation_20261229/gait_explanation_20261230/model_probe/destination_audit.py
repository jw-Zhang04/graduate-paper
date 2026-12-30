from pathlib import Path
import os,sys,hashlib
for u in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[u]='1'
from zipfile import ZipFile
from io import BytesIO
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
D=Path(__file__).resolve().parent; V=D.parents[1]; ROOT=V.parent; REPO=ROOT.parents[1]
os.environ['HAR_REPO']=str(REPO);sys.path[:0]=[str(V/'parallel_20261230/algorithm_pilot'),str(ROOT/'base_ce')]
import paired_prepare as pp
from model import Student
torch.set_num_threads(1); focus={'AICOS':('walk','down'),'KU':('walk','up'),'MOT':('up','down'),'WISDM':('walk','stairs')}
def expand(x):
 return torch.cat([x,x.norm(dim=1,keepdim=True),F.pad(x.diff(dim=2).norm(dim=1,keepdim=True),(1,0))],1)
def infer(net,feature):
 v=net.conv(feature);return net.head(torch.cat([v.mean(2),v.amax(2)],dim=1))
people=[]
with ZipFile(Path.home()/'Downloads/HAR_Intervention_1f00449d.zip') as z,torch.inference_mode():
 for ds in focus:
  print(ds,flush=True);t,raw=pp.read(ds);x=torch.tensor(raw[:,:,:3].transpose(0,2,1).copy());x/=x.square().mean((1,2),keepdim=True).sqrt();del raw
  names=pp.LABELS[ds].split(); K=len(names)
  for fold in [1,2,3]:
   test=np.flatnonzero(t.fold.to_numpy()==fold);y=t.y.to_numpy()[test];p=t.person.to_numpy()[test]
   for seed in [36101,36102]:
    model=Student('motion',K);path=f'investigation/results/runs/{ds}_{fold}_{seed}_P3.pt'; model.load_state_dict(torch.load(BytesIO(z.read(path)),map_location='cpu',weights_only=True));model.eval()
    by=np.zeros((3,4,len(test)),np.int16)
    for j,shift in enumerate([0,25,50,75]):
     offset=0
     for b in x[test].split(256):
      u=b.roll(shift,2); e=expand(u);r=u.flip((2,));e2=expand(r);assert torch.equal(e[:,:4,:].flip((2,)),e2[:,:4,:])
      for a,z0 in enumerate([infer(model,e),infer(model,e2),infer(model,e.flip((2,)))]):
       by[a,j,offset:offset+len(u)]=z0.argmax(1).numpy()
      offset+=len(u)
    for i in np.unique(p):
     for c,act in enumerate(names):
      m=(p==i)&(y==c)
      for rival,dst in enumerate(names):
       vals=(by[:,:,m]==rival).mean((1,2))*100
       people.append(dict(ds=ds,h=fold,seed=seed,person=i,action=act,destination=dst,forward=vals[0],reverse_raw=vals[1],reverse_all5=vals[2],n=int(m.sum())))
df=pd.DataFrame(people);df.to_csv(D/'destination_person.csv',index=False)
base=df.groupby(['ds','person','action','destination'])[['forward','reverse_raw','reverse_all5']].mean()
rows=[]
def q(v):
 rng=np.random.default_rng(2026304);return np.quantile(rng.choice(v,(10000,len(v)),replace=True).mean(1),[.025,.975])
for (ds,a,c),d in base.groupby(['ds','action','destination']):
 for arm in ['reverse_raw','reverse_all5']:
  v=(d[arm]-d.forward).to_numpy(); lo,hi=q(v); rows.append(dict(ds=ds,action=a,destination=c,arm=arm,n=len(v),forward=d.forward.mean(),treated=d[arm].mean(),delta=v.mean(),lo=lo,hi=hi))
s=pd.DataFrame(rows);s.to_csv(D/'destination_effects.csv',index=False)
prior=pd.read_csv(D/'reverse_effects.csv'); qa=[]
for ds,(a,b) in focus.items():
 data=base.loc[ds]; effects=[];oth=[]
 for c,r in [(a,b),(b,a)]:
  for dst,old in [(c,'multi_acc'),(r,'rival_error')]:
   v=data.xs((c,dst),level=('action','destination')); v=v.reverse_raw-v.forward
   k=prior.query("ds==@ds and action==@c and metric==@old and contrast=='reversed_vs_forward'").iloc[0]
   assert np.allclose([v.mean(),*q(v)],[k.delta,k.lo,k.hi],atol=1e-7)
  v=data.xs(c,level='action').reset_index();v=v.loc[~v.destination.isin([c,r])].groupby('person')[['forward','reverse_raw','reverse_all5']].sum();oth.append(v)
  d=data.xs((c,c),level=('action','destination'));effects.append(d)
 other=(oth[0]+oth[1])/2;acc=(effects[0]+effects[1])/2
 for tag,v in [('other_errors',other.reverse_raw-other.forward),('reverse5_minus_reverseraw_multiclass',acc.reverse_all5-acc.reverse_raw),('reverse5_minus_forward_multiclass',acc.reverse_all5-acc.forward)]:
  lo,hi=q(v);qa.append(dict(ds=ds,measurement=tag,delta=v.mean(),lo=lo,hi=hi))
sums=df.groupby(['ds','person','action','seed'])[['forward','reverse_raw','reverse_all5']].sum();assert np.max(np.abs(sums-100))<1e-6
R=pd.DataFrame(qa);R.to_csv(D/'robustness.csv',index=False);print(R.round(2).to_string(index=False))

