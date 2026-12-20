"""Refit exactly the grouping interventions in protocol.md at the locked 30 epochs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"phase7"))
from fit_projected import (SEEDS, SETS, inputs, target_path, project, make_targets, audit,
                           worker_args, init_workers, run)


def kl(x,y):
    return (x*np.log(x/y)).sum()/len(x)


def permute(u,y,fold,ds,h,seed):
    rng = np.random.default_rng([251220,(*SETS,"UTD").index(ds),h,seed])
    v = u.copy()
    for k in np.unique(fold):
        for c in np.unique(y[fold==k]):
            mask = (fold==k)&(y==c)
            v[mask] = rng.permutation(u[mask])
            assert np.array_equal(np.sort(v[mask]),np.sort(u[mask]))
    return v


def match(x,h,e,goal):
    # For a KL projection x, D(mix||e) = D(mix||x) + D(x||e) along this segment.
    lo,hi = 0.,1.
    for _ in range(42):
        mid = (lo+hi)/2
        m = x+mid*(h-x)
        if kl(m,e)<goal:
            lo = mid
        else:
            hi = mid
    assert abs(kl(m,e)-goal)<1e-10
    return m,mid


def prepare(ds,tag,d):
    tables = {}
    with np.load(target_path(ds,tag)) as file:
        for h in sorted(d.fold.unique()):
            tr = d[~d["eval"] & (d.fold!=h)]
            y,u,g = (tr[k].to_numpy() for k in ["y","person","fold"])
            assert set(u).isdisjoint(d.person[d.fold==h])
            assert tr.groupby("person").fold.nunique().eq(1).all()
            e = file[f"e_{h}"]
            assert len(e)==len(y)
            p = project(e,y,u)
            f = project(e,y,g)
            base = make_targets(y,u,e,np.random.default_rng(0))[0]["H"]
            tables[h,] = e
            tables[(h,),"fixed"] = p,f,base
            assert abs(kl(p,e)-kl(p,f)-kl(f,e))<1e-10
    return tables


def fit_pair(job):
    import train
    ds,h,seed = job
    acc,labels,person,fold,t,ev = train.tensors
    mask = fold!=h
    u,y,g = person[mask],labels.numpy()[mask],fold[mask]
    e = t[h,]
    p,f,base = t[(h,),"fixed"]
    v = permute(u,y,g,ds,h,seed)
    r = project(e,y,v)
    audit(e,r,y,v)
    assert abs(kl(r,e)-kl(r,f)-kl(f,e))<1e-10
    pair = {"P":p,"R":r}
    costs = {key:kl(z,e) for key,z in pair.items()}
    weaker = min(costs,key=costs.get)
    matched,level = match(pair[weaker],base,e,max(costs.values()))
    trial = dict(F=f,R=r,T=matched)
    if seed==SEEDS[0] and h==0:
        trial["P"] = p  # Exact replay of one original cell per teacher.
    stats = dict(h=h,seed=seed,n=len(u),matched=weaker,amount=level,changed=(u!=v).sum())
    for key,z in dict(E=e,H=base,P=p,F=f,R=r,T=matched).items():
        stats["KL_"+key] = kl(z,e)
        stats["TV_"+key] = np.abs(z-e).sum()/(2*len(u))
        stats["entropy_"+key] = -(z*np.log(z)).sum()/len(u)
    scores,rows = {},[]
    use = np.arange(len(acc),len(ev)) if len(acc)<len(ev) else np.flatnonzero(~mask)
    for key,z in trial.items():
        t[(h,),"P"] = z
        log,raw,_ = run(((h,),seed,30),("P",))
        rows.extend((a,b,key,*rest) for a,b,_,*rest in log)
        scores[key] = raw[0][1][use]
    return stats,rows,scores,v


def train_cell(ds,tag,d,x):
    start = monotonic()
    dest = OUT/ds/tag
    dest.mkdir(exist_ok=True,parents=True)
    t = prepare(ds,tag,d)
    args = worker_args(d,x,t)
    args = (*args[:-1],np.concatenate([args[0],args[-1]]))
    jobs = [(ds,h,seed) for h in sorted(d.fold.unique()) for seed in SEEDS]
    stats,rows,preds = [],[],{}
    print(ds,tag,len(jobs),"pairs",flush=True)
    with np.load(ROOT/"phase7/results"/ds/tag/"predictions.npz") as ref, ProcessPoolExecutor(
            8,initializer=init_workers,initargs=args) as pool:
        np.testing.assert_array_equal(ref["seeds"],SEEDS)
        for (_,h,seed),(item,path,scores,v) in zip(jobs,pool.map(fit_pair,jobs),strict=True):
            if "P" in scores:
                np.testing.assert_array_equal(scores["P"],ref[f"z_{h}_{seed}"][2])
            stats.append(item)
            rows.extend(path)
            block = np.stack([scores[m] for m in ("F","R","T")])
            assert np.isfinite(block).all() and block.shape[1:]==ref[f"z_{h}_{seed}"].shape[1:]
            preds[f"z_{h}_{seed}"] = block
            preds[f"group_{h}_{seed}"] = v
            if seed==SEEDS[-1]:
                print(ds,tag,h,round(monotonic()-start,1),flush=True)
    pd.DataFrame(stats).to_csv(dest/"changes.csv",index=False)
    pd.DataFrame(rows,columns="h seed arm epoch train_f1 train_nll".split()).to_csv(
        dest/"fit.csv.gz",index=False)
    np.savez_compressed(dest/"predictions.npz",arms=["F","R","T"],seeds=SEEDS,**preds)


if __name__=="__main__":
    for name in sys.argv[1:] or SETS[:3]:
        assert name in SETS[:3]
        d,x = inputs(name)
        for tag in ("tree","deep"):
            train_cell(name,tag,d,x)
