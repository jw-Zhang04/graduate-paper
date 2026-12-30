"""Independent read-only audit; no external package code run, no retraining."""
from pathlib import Path
import zipfile,io,hashlib,pandas as pd,numpy as np,torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
torch.set_num_threads(1)
b=Path(r'D:\Work\毕业论文');root=b/'studies/kd_joint_20261220'
archive=Path(r'C:\Users\ASUS\Downloads\HAR_Intervention_1f00449d.zip')
class Net(nn.Module):
 def __init__(self,k):
  super().__init__();self.conv=nn.Sequential(nn.Conv1d(5,16,7,2,3,bias=False),nn.BatchNorm1d(16),nn.ReLU(),nn.Conv1d(16,24,5,2,2,bias=False),nn.BatchNorm1d(24),nn.ReLU(),nn.Conv1d(24,32,5,2,2,bias=False),nn.BatchNorm1d(32),nn.ReLU());self.head=nn.Linear(64,k)
 def forward(self,x):
  v=self.conv(torch.cat([x,x.norm(dim=1,keepdim=True),F.pad(x.diff(dim=2).norm(dim=1,keepdim=True),(1,0))],dim=1));return self.head(torch.cat([v.mean(2),v.amax(2)],dim=1))
def interp(v,s,scale=1):
 tt=np.rint(v[:,0]*scale).astype(np.int64);i=np.argsort(tt,kind='stable');tt=tt[i];v=v[i];ts,ix,n=np.unique(tt,return_index=True,return_counts=True);xyz=np.add.reduceat(v[:,1:4],ix,axis=0)/n[:,None];ans=[]
 for a in s:
  l,r=np.searchsorted(ts,[a,a+2e9]);ticks=ts[l:r]-a
  assert r-l>=32 and np.diff(ticks,prepend=0,append=2e9).max()<=150e6
  ans.append(np.stack([np.interp(np.arange(100)*20e6,ticks,c) for c in xyz[l:r].T],axis=1))
 return np.array(ans)
arms=['P3','P6','M3','M6','Plus','Minus']
f=pd.read_csv(root/'mechanism_20261222/projection/boundary/matched/folds.csv')
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None and len(z.namelist())==418
 rel=pd.read_csv(io.BytesIO(z.read('investigation/results/release.csv')))
 for r in rel.itertuples():
  with (b/'data'/r.name).open('rb') as fp: sha=hashlib.file_digest(fp,'sha256').hexdigest()
  assert sha==r.sha256; print('release',r.ds,sha)
 assert len({hashlib.sha256(z.read(i)).hexdigest() for i in z.namelist() if i.endswith('.pt')})==144
 for ds,fn in [('MOT','MotionSense_A_DeviceMotion.zip'),('AICOS','AICOS-HAR_24304932_leg.zip'),('KU','KU-HAR_v5_raw.zip'),('WISDM','WISDM_507.zip')]:
  t=pd.read_csv(root/'independent_20261222/results/train.csv' if ds=='AICOS' else root/'selection/results'/ds/'train.csv.gz')
  t['row']=t.index;t['fold']=t.person.map(f[f.ds==ds].set_index('person').fold);print(ds,'all',len(t),'h0',sum(t.fold==0));t=t[t.fold>0].reset_index(drop=True)
  x=np.empty((len(t),100,3),np.float32)
  for h in [1,2,3]:
   with np.load(io.BytesIO(z.read(f'investigation/results/runs/{ds}_{h}.npz')),allow_pickle=False) as a:
    tr=t[t.fold!=h];ev=t[t.fold==h]
    assert np.array_equal(a['train_idx'],tr.row) and np.array_equal(a['eval_idx'],ev.row)
    assert np.array_equal(a['subject'],ev.person) and np.array_equal(a['y'],ev.y)
    assert not set(tr.person)&set(ev.person)
  with zipfile.ZipFile(b/'data'/fn) as zz:
   if ds=='MOT':
    for (p,k,j),g in t.groupby(['person','y','trial']):
     v=pd.read_csv(zz.open(f"A_DeviceMotion_data/{('dws','ups','wlk','jog','std','sit')[k]}_{j}/sub_{p}.csv"));x[g.index]=(v[['gravity.'+a for a in 'xyz']].values+v[['userAcceleration.'+a for a in 'xyz']].values)[g.start.to_numpy()[:,None]+np.arange(100)]
    a,c=(zz.read(f'A_DeviceMotion_data/sit_{i}/sub_1.csv') for i in (5,13));assert a==c
    q=t[(t.person==1)&(t.y==5)&(t.trial.isin([5,13]))];print('duplicate bytes',len(a),q.groupby(['trial','fold']).size())
   elif ds=='AICOS':
    for name,g in t.groupby('name'):x[g.index]=interp(np.loadtxt(zz.open(f'AICOS-HAR/{name}/Accelerometer.txt'),delimiter=','),g.start_ns)
   elif ds=='KU':
    paths={(Path(v).name,int(v.split('/')[1].split('.')[0])):v for v in zz.namelist() if v.endswith('.csv')}
    for (k,name),g in t.groupby(['y','file']):
     v=paths[name,(16,15,11,14,0,1)[k]];x[g.index]=interp(pd.read_csv(zz.open(v),header=None,usecols=range(4)).to_numpy(),g.start_ns,1e9)
   else:
    counts=[];disorder=0;gapmax=0;outside=0;delta=[]
    for p,g in t.groupby('person'):
     a=[pd.read_csv(io.BytesIO(zz.read(f'wisdm-dataset/raw/phone/{s}/data_{p}_{s}_phone.txt').replace(b';',b'')),header=None) for s in ('accel','gyro')]
     for k,h in g.groupby('y'):
      v=[q.loc[q[1]=='ABCDE'[k],2:].drop_duplicates() for q in a];st=max(q.iloc[0,0] for q in v)+h.window.to_numpy()*2000000000;x[h.index]=interp(v[0].to_numpy(),st)
      for q in v:
       tt=q.iloc[:,0].values.astype('int64');disorder+=int(np.any(np.diff(tt)<0));ts=np.unique(tt)
       for start in st:
        lo,hi=np.searchsorted(ts,[start,start+2000000000]);ticks=ts[lo:hi]-start;gap=np.diff(ticks,prepend=0,append=2000000000).max();gapmax=max(gapmax,gap);counts.append(hi-lo);outside+=int(hi-lo<32 or gap>150000000)
      delta.append(abs(int(v[0].iloc[0,0])-int(v[1].iloc[0,0])))
    print('WISDM windows',len(counts),'min ticks',min(counts),'max gap ns',gapmax,'invalid',outside,'nonmonotonic',disorder,'initial offset ns min/max',min(delta),max(delta))
  raw=torch.tensor(x).transpose(1,2).contiguous();raw/=raw.square().mean((1,2),keepdim=True).sqrt()
  errs=[];nflips=0
  for h in [1,2,3]:
   e=raw[(t.fold==h).values];k=t.y.nunique()
   for seed in [36101,36102]:
    for a in arms:
     path=f'investigation/results/runs/{ds}_{h}_{seed}_{a}';net=Net(k);net.load_state_dict(torch.load(io.BytesIO(z.read(path+'.pt')),map_location='cpu',weights_only=True));net.eval()
     with torch.no_grad(): p=torch.cat([net(v) for v in e.split(192)]).numpy()
     with np.load(io.BytesIO(z.read(path+'.npz')),allow_pickle=False) as q:
      assert q['logits'].shape==(len(e),k) and len(q['loss'])==450 and all(np.isfinite(q[key]).all() for key in q.files)
      errs.append(np.max(np.abs(p-q['logits'])));nflips+=np.sum(p.argmax(1)!=q['logits'].argmax(1))
  print(ds,'36 forward models',max(errs),'argmax flips',nflips,flush=True)
  if ds=='MOT':
   t0=pd.read_csv(root/'selection/results/MOT/train.csv.gz');s='investigation/results/runs/MOT_2'
   with np.load(io.BytesIO(z.read(s+'.npz')),allow_pickle=False) as v:q=t0.iloc[v['eval_idx']];y=v['y'];person=v['subject']
   ix=person==1;keep=ix&~((q.trial==13)&(q.y==5));print('dup eval',ix.sum(),keep.sum())
   for seed in [36101,36102]:
    out={}
    for a in arms:
     with np.load(io.BytesIO(z.read(s+f'_{seed}_{a}.npz')),allow_pickle=False) as v:p=v['logits'].argmax(1)
     out[a]=[f1_score(y[j],p[j],average='macro')*100 for j in (ix,keep)]
    for a,c in [('Plus','Minus'),('M6','M3'),('P6','P3'),('M6','P6'),('M3','P3')]:print(seed,a,c,np.subtract(out[a],out[c]))
