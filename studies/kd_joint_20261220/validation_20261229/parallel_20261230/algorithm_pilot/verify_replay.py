"""CPU replay of every stored formal and internal CE model on exact query windows."""
from pilot import *
rows=[]
for ds in DATASETS:
 d,x=read(ds);raw=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous();raw/=raw.square().mean((1,2),keepdims=True).sqrt()
 for h in (1,2,3):
  for p in sorted(RUN.glob(f'{ds}_{h}_*.pt')):
   stem=p.stem
   with np.load(p.with_suffix('.npz'),allow_pickle=False) as a:
    ids=a['query_row'];idx=pd.Index(d.row).get_indexer(ids);assert (idx>=0).all()
    z0=a['logits'];assert str(a['weight_sha256'])==sha_file(p) and np.isfinite(z0).all()
    net=Student('motion',d.y.nunique(),width=1);net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));net.eval()
    with torch.inference_mode():z=torch.cat([net(v) for v in raw[idx].split(192)]).numpy()
    rows.append(dict(ds=ds,h=h,stem=stem,n=len(idx),max_abs=float(abs(z-z0).max()),argmax_flips=int((z.argmax(1)!=z0.argmax(1)).sum())))
r=pd.DataFrame(rows);assert len(r)==162;r.to_csv(HERE/'replay_qa.csv',index=False)
print(r.groupby('ds').agg(n=('stem','size'),max_abs=('max_abs','max'),argmax_flips=('argmax_flips','sum')).to_string())
