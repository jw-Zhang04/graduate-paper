from pathlib import Path
import os,sys
sys.path.insert(0,os.getenv('HAR_PRIOR','investigation'))
from prepare import *
sys.path[:0]=[str(ROOT/'base_ce'),str(ROOT/'phase1')]
from model import Student,augment
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
D=Path(__file__).resolve().parent
C=D/'cache'; C.mkdir(exist_ok=True)
M=D/'new_models';M.mkdir(exist_ok=True)
R=OUT/'runs'
SEEDS=[36101,36102]
DS=['MOT','AICOS','KU','WISDM']
FOLDS=[1,2,3]
def inputs(ds,h):
    t,x=get(ds);k=t.y.nunique()
    a=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous()
    a/=a.square().mean((1,2),keepdim=True).sqrt()
    e=t.fold.values==h
    design=dict(np.load(R/f'{ds}_{h}.npz'))
    for n,v in [('eval_idx','row'),('y','y'),('subject','person')]:
        assert np.array_equal(t[v].values[e],design[n])
    assert np.array_equal(t.row.values[~e],design['train_idx'])
    assert not set(t.person[e])&set(t.person[~e])
    return k,t[~e].reset_index(drop=True),t[e].reset_index(drop=True),a[~e],a[e],design
def stem(ds,h,seed,arm):
    return (R if arm in ('P3','P6','M3','M6') else M)/f'{ds}_{h}_{seed}_{arm}'
def model(k,f):
    net=Student('motion',k).eval()
    net.load_state_dict(torch.load(f.with_suffix('.pt'),map_location='cpu',weights_only=True))
    return net
def forward(net,x):
    return torch.cat([net(xx) for xx in x.split(192)]).detach().numpy()
def channels(x):
    return torch.cat([x,x.norm(dim=1,keepdim=True),F.pad(x.diff(dim=2).norm(dim=1,keepdim=True),(1,0))],dim=1)
def summarise(rows,keys,name,B=10000):
    frame=pd.DataFrame(rows)
    frame.to_csv(D/(name+'_detail.csv'),index=False,float_format='%.9g')
    group=frame.drop(columns=['h','seed'],errors='ignore').groupby(keys+['person'],observed=True).mean().reset_index()
    group.to_csv(D/(name+'_person.csv'),index=False,float_format='%.9g')
    rng=np.random.default_rng(30127);table=[]
    for labels,gg in group.groupby(keys,observed=True):
        labels=labels if isinstance(labels,tuple) else (labels,)
        v=gg.iloc[:,len(keys)+1:].to_numpy(float)
        idx=rng.integers(0,len(gg),(B,len(gg)))
        for pos,field in enumerate(gg.columns[len(keys)+1:]):
            c=v[:,pos];c=c[np.isfinite(c)]
            if not len(c):continue
            q=c[idx].mean(1) if len(c)==len(gg) else rng.choice(c,(B,len(c))).mean(1)
            table.append([*labels,field,len(c),c.mean(),*np.quantile(q,[.025,.975]),np.sum(c>1e-12),np.sum(c< -1e-12)])
    res=pd.DataFrame(table,columns=[*keys,'measure','n','mean','lo','hi','positive','negative'])
    res.to_csv(D/(name+'.csv'),index=False,float_format='%.9g')
    return frame
def parallel(fn,items,workers=4):
    import multiprocessing as mp
    with mp.get_context('fork').Pool(int(os.getenv('HAR_JOBS',workers))) as p:
        return list(p.imap(fn,items)) if os.name=='posix' else list(map(fn,items))
