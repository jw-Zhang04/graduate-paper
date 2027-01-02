"""Change only the amount of soft supervision. Keep the Prior6 distribution among rivals."""
from source_trees import (RUN, OUT, cases, stream, tc, torch, base, mech, np, pd, N)


def adjusted(prior, one, weight, g):
    centered = g - (weight*g).sum()/weight.sum()
    return prior + centered[:, None]*(prior-one)


def fit(ds,h,seed,stem):
    dest = RUN/f'{stem}.npz'
    if dest.exists():
        return
    d = pd.read_csv(OUT/f'{ds}_d.csv.gz')
    ev = pd.read_csv(OUT/f'{ds}_ev.csv.gz')
    t = d[d.fold!=h].reset_index(drop=True)
    v = ev[ev.fold==h]
    assert set(t.person).isdisjoint(v.person)
    with np.load(OUT/f'{ds}_data.npz') as data:
        x = torch.from_numpy(data['x'][d.fold!=h])
        test = torch.from_numpy(data['query'][ev.fold==h]).cuda()
    with np.load(RUN/f'tree_{ds}_{h}.npz') as z:
        for key in ('person','y'):
            np.testing.assert_array_equal(z[key],t[key])
        raw = z['q'][np.arange(len(t)),t.y]
    by_class = t.assign(raw=raw).groupby(['person','y']).raw.mean().groupby('y').mean()
    sched = stream(t,x,h,seed)
    with np.load(OUT/f'{stem}_inputs.npz') as src:
        ids = src['ids']
        np.testing.assert_array_equal(ids,sched[1][0].cpu().numpy().ravel())
        p = torch.as_tensor(src['prior'],device='cuda')
    k = len(p)
    eye = torch.eye(k,device='cuda')
    teacher = raw[ids]
    c = by_class.to_numpy()[t.y.to_numpy()[ids]]
    # tc.solve replays a single CUDA graph. Each arm supplies g = a + b*(1-s) in its first two columns.
    arms = {}
    for name,a,b in [('Class',c,0),('Window',teacher,0),('Student',0,1),('Joint',0,teacher)]:
        plus = np.zeros((len(ids),k),'f')
        plus[:,0],plus[:,1] = a,b
        arms[name+'Plus'] = plus
        arms[name+'Minus'] = -plus
    arms['P6'] = np.zeros_like(plus)
    # The last replay is the unmodified Prior6 control. Record the student's pre-update response.
    log = torch.full((len(ids),3),torch.nan,device='cuda')
    def criterion(tag,z,i,y,w,q):
        yt,wi = y[i],w[i]
        z0 = z.detach()
        s = z0.softmax(1).gather(1,yt[:,None]).squeeze(1)
        g = q[tag][i,0] + q[tag][i,1]*(1-s)
        target = adjusted(p[yt],eye[yt],wi,g)
        log.index_copy_(0,i,torch.stack((s,(z0.argmax(1)==yt).float(),wi),1))
        cost = torch.nn.functional.cross_entropy(z,target,reduction='none')
        return (wi*cost).sum()/wi.sum(),None
    states,scores,_,_ = tc.solve(x,t,test,h,seed,N,arms,presentations=sched,criterion=criterion)
    with np.load(mech.path(ds,h,seed,N,1)) as old:
        for key in ('y','person'):
            np.testing.assert_array_equal(v[key],old[key])
        np.testing.assert_array_equal(scores['P6'],old['Prior6'])
    trace = log.cpu().numpy()
    assert np.isfinite(trace).all() and (trace[:,2]>0).all()
    assert all(np.isfinite(z).all() for z in scores.values())
    torch.save(states,dest.with_suffix('.pt'))
    tmp = dest.with_suffix('.pending.npz')
    np.savez_compressed(tmp,person=v.person.values,y=v.y.values,trace=trace,**scores)
    tmp.replace(dest)
    print(stem,'P6 matched',flush=True)


def check():
    w = torch.tensor([0.4,1.,2.])
    one = torch.eye(3)
    p = one*.9+.1/3
    for g in (torch.tensor([0.,.4,1.]),torch.tensor([-1.,0.,-.8]),torch.zeros(3)):
        q = adjusted(p,one,w,g)
        assert q.min()>=0 and torch.allclose(q.sum(1),torch.ones(3))
        assert torch.allclose(w@q.diag(),w@p.diag())
        assert torch.allclose(q+adjusted(p,one,w,-g),2*p)


if __name__=='__main__':
    check()
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for args in cases():
            fit(*args)
    torch.cuda.synchronize()
