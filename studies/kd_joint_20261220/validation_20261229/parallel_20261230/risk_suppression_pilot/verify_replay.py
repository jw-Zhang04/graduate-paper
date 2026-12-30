"""CPU forward replay of all strict-suppression formal models."""
from risk import *
rows=[]
for ds in DS:
 d,x=prev.read(ds);raw=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous();raw/=raw.square().mean((1,2),keepdims=True).sqrt()
 for h in H:
  for seed in SEEDS:
   for arm in ARMS:
    path=RUN/f'{ds}_{h}_{seed}_{arm}.pt'
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as a:
     idx=pd.Index(d.row).get_indexer(a['query_row']);assert (idx>=0).all()
     z0=a['logits'];assert str(a['weight_sha256'])==fhash(path)
     net=prev.Student('motion',d.y.nunique(),width=1);net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));net.eval()
     with torch.no_grad():z=torch.cat([net(v) for v in raw[idx].split(192)]).numpy()
     rows.append(dict(ds=ds,h=h,seed=seed,arm=arm,n=len(idx),max_abs=float(abs(z-z0).max()),argmax_flips=int((z.argmax(1)!=z0.argmax(1)).sum())))
Q=pd.DataFrame(rows);assert len(Q)==144
Q.to_csv(HERE/'replay_qa.csv',index=False)
print(Q.groupby('ds').agg(n=('arm','size'),max_abs=('max_abs','max'),argmax_flips=('argmax_flips','sum')).to_string())
