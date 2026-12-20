"""Predict competitors out of person, using only the student sensors and hard labels."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0,str(HERE.parent/"phase7"))
from fit_projected import SETS, inputs, init_workers, run, worker_args, name

PILOT = 9301


def pilot(held):
    return run((held,PILOT,30),("CE",))[1][0][1]


def competitors(y,z):
    a = z.copy()
    a[np.arange(len(y)),y] = -np.inf
    return a.argmax(1)


def read_pilot(ds,d):
    train = d[~d["eval"]]
    f = train.fold.to_numpy()
    test = d[d["eval"]] if d["eval"].any() else d
    with np.load(OUT/ds/"pilots.npz") as a:
        np.testing.assert_array_equal(a["fold"],f)
        np.testing.assert_array_equal(a["person"],train.person)
        np.testing.assert_array_equal(a["y"],train.y)
        ztest = np.empty((len(test),d.y.nunique()))
        for h in np.unique(f):
            ztest[test.fold==h] = a["test_"+str(h)]
        pools = {}
        for size in (1,2):
            for held in combinations(range(d.fold.nunique()),size):
                keep = ~np.isin(f,held)
                z = np.full((len(f),d.y.nunique()),np.nan)
                for j in np.unique(f[keep]):
                    x = tuple(sorted((*held,int(j))))
                    z[f==j] = a["dev_"+name(x)][f[np.isin(f,x)]==j]
                assert np.isfinite(z[keep]).all() and np.isnan(z[~keep]).all()
                pools[held] = competitors(a["y"][keep],z[keep])
        return pools,ztest


def train(ds):
    d,x = inputs(ds)
    a,y,people,f,_,test = worker_args(d,x,None)
    ev = d[d["eval"]] if len(test) else d
    folds = range(d.fold.nunique())
    assert len(set(people)) == d.person.nunique()
    arrays = dict(fold=f,person=people,y=y,seed=PILOT)
    jobs = [s for n in (1,2,3) for s in combinations(folds,n)]
    for s in jobs:
        m = np.isin(f,s)
        assert set(people[m]).isdisjoint(people[~m]) and len(np.unique(y[~m]))==d.y.nunique()
    print(ds,"cross-fitting",len(jobs),"student models",flush=True)
    args = (a,y,people,f,None,np.concatenate([a,test]))
    with ProcessPoolExecutor(8,initializer=init_workers,initargs=args) as pool:
        for held,z in zip(jobs,pool.map(pilot,jobs),strict=True):
            assert z.shape==(len(d),d.y.nunique()) and np.isfinite(z).all()
            if len(held)==1:
                arrays["test_"+name(held)] = (z[len(a):] if len(test) else z)[ev.fold==held[0]]
            else:
                arrays["dev_"+name(held)] = z[:len(a)][np.isin(f,held)]
    (OUT/ds).mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/ds/"pilots.npz",**arrays)
    r,v = read_pilot(ds,d)
    print(ds,"done",len(r),"training pools",v.shape,flush=True)


if __name__=="__main__":
    for ds in sys.argv[1:] or SETS:
        train(ds)
