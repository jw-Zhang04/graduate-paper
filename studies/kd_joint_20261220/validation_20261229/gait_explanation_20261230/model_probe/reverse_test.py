from pathlib import Path
import os,sys
for u in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[u]='1'
from zipfile import ZipFile
from io import BytesIO
import numpy as np,pandas as pd,torch
A=Path(__file__).resolve().parent; V=A.parents[1]; ROOT=V.parent; REPO=ROOT.parents[1]
os.environ["HAR_REPO"]=str(REPO);sys.path[:0]=[str(V/"parallel_20261230/algorithm_pilot"),str(ROOT/"base_ce")]
import paired_prepare as pp
from model import Student
torch.set_num_threads(1)
focus={"KU":"walk/up","AICOS":"walk/down","MOT":"up/down","WISDM":"walk/stairs"}
data=[]
with ZipFile(Path.home()/"Downloads/HAR_Intervention_1f00449d.zip") as z, torch.inference_mode():
 for ds,pair in focus.items():
  print('reading',ds,flush=True); d,x=pp.read(ds); y=d.y.to_numpy();p=d.person.to_numpy();f=d.fold.to_numpy();assert set(f)=={1,2,3}
  raw=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous();raw/=raw.square().mean((1,2),keepdims=True).sqrt();del x
  a,b=[pp.LABELS[ds].split().index(u) for u in pair.split('/')];k=d.y.nunique()
  for h in (1,2,3):
   te=np.flatnonzero((f==h)&np.isin(y,[a,b])); g=raw[te]; Y=y[te];P=p[te]
   meta=np.load(BytesIO(z.read(f'investigation/results/runs/{ds}_{h}.npz')))
   it=np.flatnonzero(f==h);ind=meta['eval_idx']
   options=[ind,pd.Index(d.row).get_indexer(ind)];ok=[i for i in options if np.array_equal(np.sort(i),it) and np.array_equal(p[i],meta['subject']) and np.array_equal(y[i],meta['y'])]
   assert ok; idx=pd.Index(ok[0]).get_indexer(te);assert (idx>=0).all()
   for seed in (36101,36102):
    base=f'investigation/results/runs/{ds}_{h}_{seed}_P3'; net=Student('motion',k);net.load_state_dict(torch.load(BytesIO(z.read(base+'.pt')),map_location="cpu",weights_only=True));net.eval()
    ref=np.load(BytesIO(z.read(base+'.npz')))['logits'][idx]
    for shift in [0,25,50,75]:
     sham=g.roll(shift,dims=2)
     for rev,inp in [(False,sham),(True,sham.flip((2,)))]:
      sc=torch.cat([net(v) for v in inp.split(192)]).numpy()
      if shift==0 and not rev:assert np.max(np.abs(sc-ref))<1e-3 and np.array_equal(sc.argmax(1),ref.argmax(1))
      for person in np.unique(P):
       for c,r in [(a,b),(b,a)]:
        keep=(P==person)&(Y==c);u=sc[keep];assert len(u)
        data.append(dict(ds=ds,pair=pair,h=h,person=person,seed=seed,shift=shift,reverse=int(rev),action=pp.LABELS[ds].split()[c],multi_acc=100*(u.argmax(1)==c).mean(),rival_error=100*(u.argmax(1)==r).mean(),margin=np.mean(u[:,c]-u[:,r]),pair_acc=100*(u[:,c]>u[:,r]).mean()))
R=pd.DataFrame(data);R.to_csv(A/'reverse_person.csv',index=False)
metrics=['multi_acc','rival_error','margin','pair_acc'];both=R.groupby(['ds','pair','person','seed','shift','reverse'])[metrics].mean().reset_index();both['action']='balanced';R=pd.concat([R,both],ignore_index=True);rows=[]
for (ds,pair,action),d in R.groupby(['ds','pair','action']):
 for metric in metrics:
  u=d.groupby(['person','shift','reverse'])[metric].mean().unstack(['shift','reverse'])
  for contrast,x,y in [('reversed_vs_forward',u.xs(1,axis=1,level='reverse').mean(1),u.xs(0,axis=1,level='reverse').mean(1)),('reverse0_vs_forward0',u[0,1],u[0,0]),('shifted_forward_vs_original',u.xs(0,axis=1,level='reverse')[[25,50,75]].mean(1),u[0,0])]:
   v=(x-y).to_numpy();b=np.random.default_rng(2026304).choice(v,(10000,len(v))).mean(1);lo,hi=np.quantile(b,[.025,.975])
   rows.append(dict(ds=ds,pair=pair,action=action,metric=metric,contrast=contrast,n=len(v),treatment=x.mean(),control=y.mean(),delta=v.mean(),lo=lo,hi=hi,n_pos=(v>0).sum()))
q=pd.DataFrame(rows);q.to_csv(A/'reverse_effects.csv',index=False);print(q[(q.action=='balanced')&(q.metric=='multi_acc')].round(2).to_string(index=False))

