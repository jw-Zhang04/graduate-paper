"""Run only class-level supervision on the existing 1200-step streams."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'prior_time_20270102'))
from pilot_inputs import vt,base,mech,OUT,DATA,SEEDS,EXTRA,N,stream,torch,tc
from validation_20261229.collection_check import LABELS

RUN=OUT.parent/D.name
ARMS=('P6','Coarse','Reverse','Group')


def cases():
    for ds in DATA:
        for h in vt.FOLDS:
            for seed in SEEDS if ds=='AICOS' else SEEDS+EXTRA:
                yield ds,h,seed,f'{ds}_{h}_{seed}'


def matrices(ds,p):
    lab=LABELS[ds]
    static=np.isin(lab,['sit','stand'])
    k=len(lab)
    c,r=p.copy(),p.copy()
    g=np.eye(k)*(0.9+0.1/k)
    for y in range(k):
        same=np.flatnonzero((static==static[y])&(np.arange(k)!=y))
        other=np.flatnonzero(static!=static[y])
        for cols in (same,other):
            c[y,cols]=p[y,cols].mean(dtype=float)
        g[y,same]=.1*(1-1/k)/len(same)
        order=same[np.argsort(p[y,same])]
        r[y,order]=p[y,order[::-1]]
        np.testing.assert_allclose(c[y,same].sum(),p[y,same].sum(),atol=1e-7)
    np.testing.assert_array_equal(np.sort(p,axis=1),np.sort(r,axis=1))
    for m in (c,r,g):
        assert m.min()>=0
        np.testing.assert_allclose(m.sum(1),1,atol=2e-7)
        np.testing.assert_array_equal(m.diagonal().astype('f'),p.diagonal())
    return dict(zip(ARMS,(p,c,r,g.astype('f'))))


def fit(ds,h,seed,stem):
    dest=RUN/(stem+'.npz')
    if dest.exists():return
    d=pd.read_csv(OUT/f'{ds}_d.csv.gz')
    ev=pd.read_csv(OUT/f'{ds}_ev.csv.gz')
    tr=d.fold.to_numpy()!=h
    t=d[tr].reset_index(drop=True)
    v=ev[ev.fold==h]
    assert set(t.person).isdisjoint(v.person)
    with np.load(OUT/f'{ds}_data.npz') as data:
        x=torch.from_numpy(data['x'][tr])
        test=torch.from_numpy(data['query'][ev.fold==h]).cuda()
    sched=stream(t,x,h,seed)
    with np.load(OUT/f'{stem}_inputs.npz') as src:
        ids=src['ids']
        np.testing.assert_array_equal(ids,sched[1][0].cpu().numpy().ravel())
        m=matrices(ds,src['prior'])
        q={name:row[t.y.values[ids]] for name,row in m.items()}
    states,scores,_,_=tc.solve(x,t,test,h,seed,N,q,presentations=sched,criterion=base.soft_ce)
    with np.load(mech.path(ds,h,seed,N,1)) as old:
        for key in ('y','person'):np.testing.assert_array_equal(v[key],old[key])
        np.testing.assert_array_equal(scores['P6'],old['Prior6'])
    assert all(np.isfinite(y).all() for y in scores.values())
    tmp=dest.with_suffix('.pending.npz')
    torch.save(states,dest.with_suffix('.pt'))
    np.savez_compressed(tmp,person=v.person.values,y=v.y.values,**scores)
    tmp.replace(dest)
    print(stem,'P6 matched',flush=True)


if __name__=='__main__':
    RUN.mkdir(exist_ok=True,parents=True)
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for args in cases():fit(*args)
    torch.cuda.synchronize()
