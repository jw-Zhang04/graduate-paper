"""Freeze a common step count using only LS10 validation on the three training folds."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "selection"))
from inner_fit import DS, FOLDS, STEPS, SEEDS_IN, base, torch, data, solve, streams
from targets import SMOOTH


def partition(ds, d, ev):
    old = d.groupby("person").fold.first()
    rng = np.random.default_rng([20261224, 1, DS.index(ds)])
    parts = pd.DataFrame(dict(old=old, fold=rng.permutation(old.to_numpy())))
    for table in (d, ev):
        table["fold"] = table.person.map(parts.fold)
        assert table.fold.notna().all() and set(table.person) == set(parts.index)
    return parts.reset_index().assign(ds=ds)


def extend(sched, n, key, seed):
    ix = np.arange(min(600,n))
    if n == 1200:
        ix = np.r_[ix, np.random.default_rng([20261224,key,seed]).permutation(600)]
    assert len(ix) == n
    init, items, state = sched
    if n > 600:
        ids = torch.as_tensor(ix, device="cuda")
        items = [a[ids] for a in items]
        items[-1][600:] = .0003
    assert len(items[0]) == n
    return (init, items, state), ix


def inner(ds):
    d, _, x, ev, query = data(ds)
    split = partition(ds,d,ev)
    rows = []
    k = d.y.nunique()
    for a,b in combinations(FOLDS,2):
        key = 20+10*a+b
        keep = d.fold.isin([a,b]).to_numpy()
        val = ~ev.fold.isin([a,b]).to_numpy()
        train, test = x[keep], query[val].cuda()
        t, v = d[keep].reset_index(drop=True), ev[val].reset_index(drop=True)
        assert set(t.person).isdisjoint(v.person)
        for seed in SEEDS_IN:
            sched, _ = extend(streams(train,key,seed,600,k),1200,key,seed)
            y = t.y.to_numpy()[sched[1][0].cpu().numpy().ravel()]
            q = (1-SMOOTH)*np.eye(k)[y]+SMOOTH/k
            scores = {}
            obs = {n: lambda arm,net,n=n: scores.update({n:base.predict(net,test)}) for n in STEPS[:-1]}
            _, end, _, _ = solve(train,t,test,key,seed,1200,{"LS10":q.astype("float32")},
                                  presentations=sched,criterion=base.soft_ce,observers=obs)
            scores[1200] = end["LS10"]
            for n,z in scores.items():
                pred = z.argmax(1)
                for person,ix in v.groupby("person").indices.items():
                    fold = v.fold.iat[ix[0]]
                    h, = set(FOLDS)-{a,b,fold}
                    cm = np.bincount(k*v.y.values[ix]+pred[ix],minlength=k*k).reshape(k,k)
                    assert (cm.sum(1)>0).all()
                    f1 = 200*(cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
                    rows.append((ds,h,a,b,fold,person,seed,n,f1))
        print(ds,a,b,"validated",flush=True)
    return split, pd.DataFrame(rows, columns="ds h a b v person seed steps F1".split())


def choose(parts, val):
    assert not val.duplicated(["ds","h","person","seed","steps"]).any()
    assert (np.sort(val[["a","b","v","h"]],axis=1)==np.arange(4)).all()
    assert len(val)==len(parts)*3*len(SEEDS_IN)*len(STEPS)
    assert val.F1.between(0,100).all()
    assert val.merge(parts,on=["ds","person"],validate="many_to_one").eval("fold == v").all()
    x = val.pivot_table(index=["ds","h","steps"], columns="seed",values="F1")
    x["mean"] = x.mean(axis=1)
    plan = x.groupby(level=["ds","h"]).idxmax().map(lambda key: key[-1])
    return plan.rename(columns={"mean":"steps",24101:"seed1",24102:"seed2"}).rename_axis(columns=None).reset_index()


if __name__ == "__main__":
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        parts,val = (pd.concat(t,ignore_index=True) for t in zip(*(inner(ds) for ds in DS)))
    torch.cuda.synchronize()
    parts.to_csv(HERE/"folds.csv",index=False)
    val.to_csv(HERE/"validation.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    plan = choose(parts,val)
    plan.to_csv(HERE/"steps.csv",index=False)
    print(plan)
