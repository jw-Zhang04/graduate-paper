"""Nested training of the competitor-constrained student Q and the mismatched control M."""
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, repeat
from time import monotonic
import numpy as np
import pandas as pd

from rivals import OUT, SETS, inputs, read_pilot, worker_args, run, init_workers, name
from fit_projected import targets, make_targets, SEEDS, GRID, select
from protect import protect

ARMS = ("Q","M")


def check(z,h,y,u,r):
    i = np.arange(len(y))
    np.testing.assert_array_equal(z[i,y],h[i,y])
    np.testing.assert_allclose(z.sum(1),1,rtol=0,atol=1e-12)
    _,g = np.unique(np.column_stack([u,y]),axis=0,return_inverse=True)
    delta = np.zeros((g.max()+1,z.shape[1]))
    np.add.at(delta,g,z-h)
    assert np.isfinite(z).all() and z.min()>0 and (z[i,r]<=h[i,r]).all()
    assert abs(delta).max()<1.1e-10
    return (abs(delta).max(),(h[i,r]-z[i,r]).mean(),abs(z-h).sum(1).mean()/2)


def train_outer(job):
    from train import tensors
    held,seed,_ = job
    _,labels,person,fold,t, _ = tensors
    idx = fold!=held[0]
    y,u,e,r = labels.numpy()[idx],person[idx],t[held],t[held,"r"]
    a,donor = make_targets(y,u,e,np.random.default_rng([184,held[0],seed]))
    m = protect(e,a["H"],y,u,r,donor)
    t[held,"M"] = m
    rows,pred,src = run(job,ARMS)
    np.testing.assert_array_equal(src,donor)
    return rows,np.asarray(pred),check(m,a["H"],y,u,r)


def train(ds,tag,d,x,rivals):
    start = monotonic()
    dest = OUT/ds/tag
    dest.mkdir(parents=True,exist_ok=True)
    seeds = SEEDS[:3] if ds=="PAMAP2" else SEEDS
    dev = d[~d["eval"]]
    n = len(dev)
    folds = range(d.fold.nunique())
    t = targets(ds,tag,d,x,dest)
    log = []
    for held,r in rivals.items():
        f = dev[~dev.fold.isin(held)]
        y,u = f.y.to_numpy(),f.person.to_numpy()
        h = make_targets(y,u,t[held],np.random.default_rng(0))[0]["H"]
        q = protect(t[held],h,y,u,r)
        log.append((name(held),"Q",0,*check(q,h,y,u,r)))
        t[held,"Q"] = q
        t[held,"r"] = r
        del t[held,"P"]
    args = worker_args(d,x,t)
    args = (*args[:-1],np.concatenate([args[0],args[-1]]))
    print(ds,tag,"targets ready",round(monotonic()-start,1),flush=True)
    with ProcessPoolExecutor(9,initializer=init_workers,initargs=args) as pool:
        jobs = [(s,seed,None) for s in combinations(folds,2) for seed in seeds]
        rows = []
        for j,(batch,_,_) in enumerate(pool.map(run,jobs,repeat(("Q",))),1):
            rows.extend(batch)
            if j%36==0:
                print(ds,tag,"inner",j,round(monotonic()-start,1),flush=True)
        fields = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows,columns=fields)
        assert len(val)==len(jobs)*2*len(GRID) and val.h.ne(val.v).all()
        assert not val.duplicated(fields[:5]).any() and np.isfinite(val[fields[5:]]).all().all()
        val.to_csv(dest/"inner.csv.gz",index=False)
        curve,best = select(val,dev.groupby("fold").person.nunique())
        pick = best.set_index("h").epoch
        curve.assign(selected=curve.h.map(pick)).to_csv(dest/"selection.csv",index=False)
        jobs = [((h,),s,dict(Q=int(pick[h]),M=30)) for h in folds for s in seeds]
        rows,raw = [],{}
        for job,(batch,z,audit) in zip(jobs,pool.map(train_outer,jobs),strict=True):
            (h,),seed,_ = job
            log.append((str(h),"M",seed,*audit))
            rows.extend(batch)
            assert z.shape==(2,2,len(d),d.y.nunique()) and np.isfinite(z).all()
            ev = np.arange(n,len(d)) if n<len(d) else np.flatnonzero(args[3]==h)
            raw[f"fit_{h}_{seed}"] = z[:,1,:n][:,args[3]!=h]
            raw[f"z_{h}_{seed}"] = z[:,1][:,ev]
            if pick[h]!=30:
                raw[f"early_{h}_{seed}"] = z[0,0,ev]
            if seed==seeds[-1]:
                print(ds,tag,"outer",h,round(monotonic()-start,1),flush=True)
    assert len(rows)==len(jobs)*len(GRID)*len(ARMS)
    pd.DataFrame(rows,columns="h seed arm epoch train_f1 train_nll".split()).to_csv(
        dest/"fit.csv.gz",index=False)
    pd.DataFrame(log,columns="held arm seed column_error mean_cut mean_tv".split()).to_csv(
        dest/"constraints.csv",index=False)
    np.savez_compressed(dest/"predictions.npz",**raw,arms=ARMS,seeds=seeds,epochs=pick.to_numpy())
    print(ds,tag,"complete",pick.to_dict(),flush=True)


if __name__=="__main__":
    for ds in sys.argv[1:] or SETS:
        d,x = inputs(ds)
        r,_ = read_pilot(ds,d)
        for tag in ("tree","deep") if ds!="PAMAP2" else ("tree",):
            train(ds,tag,d,x,r)
