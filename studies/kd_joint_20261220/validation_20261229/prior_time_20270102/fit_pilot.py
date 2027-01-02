"""Paired 1200-step training. No held labels or scores used in fitting."""
import time
from pilot_inputs import OUT, DATA, SEEDS, N, base, vt, mech, stream, np, pd, torch
from torch import nn
from torch.nn import functional as F

CORE = ('CE','P6','P6J')
ALL = CORE + ('CEJ','P6Perm','P6A')


def features(net,b,pool):
    dv=F.pad(b.diff(dim=2).norm(dim=1,keepdim=True),(1,0))
    m=net.conv(torch.cat([b,b.norm(dim=1,keepdim=True),dv],1))
    if pool=='mean':return m.mean(2)
    if pool=='max':return m.amax(2)
    return torch.cat([m.mean(2),m.amax(2)],1)


def prepare(t,src,batch,seed,h):
    ids=src['ids']
    np.testing.assert_array_equal(ids,batch.cpu().numpy().ravel())
    k=t.y.nunique()
    y=t.y.to_numpy()[ids]
    hard=np.eye(k,dtype='f')[y]
    prior=src['prior'][y]
    w=vt.ce.weights(t.person.to_numpy(),t.y.to_numpy(),k)[ids].reshape(N,-1)
    wt=(w/w.sum(1,keepdims=True)).ravel()
    def scale(key):
        v=src[key].astype(float)
        v-=np.average(v,axis=0,weights=wt)
        return (v/np.sqrt(np.average(v*v,axis=0,weights=wt))).astype('f')
    j,a=scale('J'),scale('A')
    rng=np.random.default_rng([58193,h,seed])
    ix=np.arange(len(ids))
    for group in t.iloc[ids].groupby(['person','y']).indices.values():
        ix[group]=rng.permutation(group)
    np.testing.assert_array_equal(t.person.values[ids],t.person.values[ids[ix]])
    np.testing.assert_array_equal(y,y[ix])
    out={}
    for name in ALL:
        label=hard if name.startswith('CE') else prior
        aux={'P6Perm':j[ix],'P6A':a}.get(name,j)
        strength=0. if name in ('CE','P6') else .1
        out[name]=torch.from_numpy(np.c_[label,aux,np.full(len(j),strength,'f')].reshape(N,96,k+6))
    return out,torch.tensor(w,device='cuda',dtype=torch.float32)


def run_pool(init,items,targets,w,pool,seed,h,test,arms,*,adjust_target=None):
    k=init.head.out_features
    torch.manual_seed(101*seed+h)
    net=vt.Student('motion',k)
    net.load_state_dict(init.state_dict())
    if pool!='both':
        net.head=nn.Linear(32,k)
    dim=net.head.in_features
    net.aux=nn.Linear(dim,5)
    init_state={key:v.cuda() for key,v in net.state_dict().items()}
    net.cuda()
    buffers=[a[0].clone() for a in items[1:]]+[w[0].clone()]
    b,mask,lr,weight=buffers
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01,capturable=True,fused=True)
    full=torch.empty_like(targets['P6'],device='cuda')
    labels=torch.empty_like(full[0])
    def step():
        opt.zero_grad(set_to_none=True)
        z=features(net,b,pool)
        logits=net.head(z*mask[:,:dim])
        target=labels[:,:k] if adjust_target is None else adjust_target(logits.detach(),labels)
        ce=F.cross_entropy(logits,target.contiguous(),reduction='none')
        aux=(net.aux(z)-labels[:,k:k+5]).square().mean(1)
        cost=(weight*(ce+labels[:,-1]*aux)).sum()/weight.sum()
        cost.backward()
        opt.step()
        return cost
    labels.copy_(targets['P6J'][0])
    for _ in range(3):step()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        loss=step()
    result,weights={},{}
    for name in arms:
        net.train()
        net.load_state_dict(init_state)
        for st in opt.state.values():
            for val in st.values():val.zero_()
        full.copy_(targets[name])
        for j in range(N):
            for dest,x in zip(buffers,[*items[1:],w]):dest.copy_(x[j])
            labels.copy_(full[j])
            graph.replay()
        assert torch.isfinite(loss) and net.conv[1].num_batches_tracked==N
        assert all(st['step']==N for st in opt.state.values())
        tag=name if pool=='both' else name+'_'+pool
        net.eval()
        with torch.no_grad():
            v=torch.cat([net.head(features(net,x,pool)) for x in test.split(512)])
            assert torch.isfinite(v).all()
            result[tag]=v.cpu().numpy()
        weights[tag]={key:x.cpu() for key,x in net.state_dict().items()}
    return result,weights


def fit(ds,h,seed,follow=False,controls=False):
    stem=f'{ds}_{h}_{seed}'
    d=pd.read_csv(OUT/f'{ds}_d.csv.gz')
    ev=pd.read_csv(OUT/f'{ds}_ev.csv.gz')
    tr=d.fold.to_numpy()!=h
    t=d[tr].reset_index(drop=True)
    held=ev[ev.fold==h]
    assert not set(held.person)&set(t.person)
    with np.load(OUT/f'{ds}_data.npz') as data:
        x=torch.from_numpy(data['x'][tr])
        test=torch.from_numpy(data['query'][ev.fold==h]).cuda()
    init,items,_=stream(t,x,h,seed)
    with np.load(OUT/f'{stem}_inputs.npz') as src:
        targets,w=prepare(t,src,items[0],seed,h)
    result=dict(y=held.y.values,person=held.person.values)
    pools={'both':ALL,'mean':CORE,'max':CORE}
    if controls:
        pools={'both':('P6Perm','P6A')}
        stem+='_controls'
    elif follow:
        pools={'max':('LS10',)} if seed in SEEDS else {'both':('P6','P6J'),'max':(*CORE,'LS10')}
        k=t.y.nunique()
        ls=targets['CE'].clone()
        ls[:,:,:k]=(.9*ls[:,:,:k].double()+.1/k).float()
        targets['LS10']=ls
        stem+='_more'
    weights={}
    with np.load(mech.path(ds,h,seed,N,1)) as old:
        for key in ('y','person'):np.testing.assert_array_equal(old[key],result[key])
        for pool,arms in pools.items():
            scores,states=run_pool(init,items,targets,w,pool,seed,h,test,arms)
            if pool=='both':
                for name,key in [('CE','CE'),('P6','Prior6')]:
                    if name not in scores:continue
                    diff=abs(scores[name]-old[key]).max()
                    flips=(scores[name].argmax(1)!=old[key].argmax(1)).sum()
                    print(stem,name,'replay',diff,flips,flush=True)
                    assert diff<1e-4 and flips==0
            result.update(scores)
            weights.update(states)
    torch.save(weights,OUT/f'{stem}.pt')
    tmp=OUT/f'{stem}.pending.npz'
    np.savez_compressed(tmp,**result)
    tmp.replace(OUT/f'{stem}.npz')


if __name__=='__main__':
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in DATA:
            for h in vt.FOLDS:
                for s in SEEDS:
                    if (OUT/f'{ds}_{h}_{s}.npz').exists():continue
                    start=time.perf_counter()
                    fit(ds,h,s)
                    print(ds,h,s,'12 runs',round(time.perf_counter()-start,2),flush=True)
    torch.cuda.synchronize()
