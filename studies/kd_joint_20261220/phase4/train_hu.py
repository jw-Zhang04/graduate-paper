"""Train H_u with the unchanged phase-one student and cross-fitted training pools."""
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, repeat
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"phase3"))
from references import data, OUT as REAL
from teacher import FIRST, HERE as SECOND, name
from inputs import load_data, teacher_features
from train import SEEDS, GRID, teachers, init_workers, run, worker_args
from mechanism import read_models
from learn import select

import numpy as np
import pandas as pd


def shared(q,fit):
    """Preserve each true probability and the complete group mean."""
    _,g = np.unique(fit[["person","y"]].to_numpy(),axis=0,return_inverse=True)
    ix = np.arange(len(g)),fit.y.to_numpy()
    sums = np.zeros((g.max()+1,q.shape[1]))
    np.add.at(sums,g,q)
    x = sums[g]
    x[ix] = 0
    x /= x.sum(1,keepdims=True)
    x *= (1-q[ix])[:,None]
    x[ix] = q[ix]
    recovered = np.zeros_like(sums)
    np.add.at(recovered,g,x)
    np.testing.assert_array_equal(x[ix],q[ix])
    assert x.min()>=0
    np.testing.assert_allclose(x.sum(1),1,atol=1e-12,rtol=0)
    err = np.max(np.abs(sums-recovered)/np.bincount(g)[:,None])
    assert err<1e-12
    return x,(len(fit),len(sums),err)


def prepare(ds,tag,d,raw):
    folds = range(d.fold.nunique())
    dev = d[~d["eval"]]
    real = not d["eval"].any()
    test = d if real else d[d["eval"]].reset_index(drop=True)
    old,new = FIRST/"results"/ds, SECOND/"results"/ds
    pamap = HERE.parent/"external/pamap2/results" if ds=="PAMAP2" else None
    if real:
        with np.load((pamap or REAL/tag)/"predictions.npz") as a:
            np.testing.assert_array_equal(a["seeds"],SEEDS[:3] if pamap else SEEDS)
            ref = a["logits"][0,list(a["methods"]).index("H"),list(a["endpoints"]).index("30")]
    else:
        ref = read_models(tag,old,new,test)[0][0,1,1]
    if tag=="tree" and (not real or pamap):
        pools,q,_ = teachers(d,teacher_features(raw),person_cv=real)
        saved = pamap/"teachers.npz" if pamap else old/"targets.npz"
        with np.load(saved) as f, np.load(saved if pamap else old/"predictions.npz") as z:
            np.testing.assert_array_equal(q,z["reference"])
            for h in folds:
                np.testing.assert_array_equal(pools[h,],f[f"e_{h}"])
    else:
        with np.load((REAL/tag if real else new)/"teachers.npz") as f:
            pools = {s:f["e_"+name(s)] for n in (1,2) for s in combinations(folds,n)}
    checks = []
    for held,q in list(pools.items()):
        fit = dev[~dev.fold.isin(held)]
        assert set(fit.person).isdisjoint(d.person[d.fold.isin(held)])
        assert q.shape==(len(fit),d.y.nunique())
        if len(held)==1:
            pools[held,"original"] = q
        pools[held],check = shared(q,fit)
        checks.append((name(held),*check))
    return pools,test.fold.to_numpy(),ref,checks


def replay(h):
    # Replay H with original E hints in a worker, then restore the pooled targets.
    from train import tensors
    hints = tensors[4]
    target = hints[h,]
    hints[h,] = hints[(h,),"original"]
    try:
        return run(((h,),SEEDS[0],GRID[-1]),("H",))[1][0][1]
    finally:
        hints[h,] = target


def train_one(ds,tag,d,raw,workers):
    start = monotonic()
    seeds = SEEDS[:3] if ds=="PAMAP2" else SEEDS
    whole = not d["eval"].any()
    print(ds,tag,"preparing",flush=True)
    pools,fold,ref,checks = prepare(ds,tag,d,raw)
    dest = HERE/"results"/ds/tag
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(checks,columns=["held","windows","groups","max_mean_error"]).to_csv(dest/"checks.csv",index=False)
    counts = d.groupby("fold").person.nunique()
    folds = range(len(counts))
    args = worker_args(d,raw,pools)
    with ProcessPoolExecutor(workers,initializer=init_workers,initargs=args) as pool:
        for h,p in enumerate(pool.map(replay,folds)):
            mask = fold==h
            np.testing.assert_array_equal(p if whole else p[mask],ref[mask])
        print(ds,tag,"H logits matched",len(counts),"folds",flush=True)
        # As in phase2/reverse.py, the E branch directly consumes the supplied targets.
        jobs = [(s,seed,None) for s in combinations(folds,2) for seed in seeds]
        rows = []
        for n,(batch,_,_) in enumerate(pool.map(run,jobs,repeat(("E",))),1):
            rows.extend(batch)
            if n%36==0 or n==len(jobs):
                print(ds,tag,f"{monotonic()-start:.0f}s inner {n}/{len(jobs)}",flush=True)
        cols = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows,columns=cols).assign(arm="Hu")
        assert len(val)==len(jobs)*2*len(GRID) and val.h.ne(val.v).all()
        assert not val.duplicated(cols[:5]).any() and np.isfinite(val[cols[5:]]).all().all()
        val.to_csv(dest/"inner.csv.gz",index=False)
        curve,best = select(val,counts)
        pick = best.set_index("h").epoch
        curve.assign(selected=curve.h.map(pick)).to_csv(dest/"curves.csv",index=False)
        jobs = [((h,),s,int(pick[h])) for h in folds for s in seeds]
        z = np.full((len(seeds),2,len(fold),d.y.nunique()),np.nan,dtype="float32")
        rows = []
        for job,(batch,preds,_) in zip(jobs,pool.map(run,jobs,repeat(("E",))),strict=True):
            (h,),seed,_ = job
            rows.extend(batch)
            use = fold==h
            p = np.array(preds[0])
            z[seeds.index(seed)][:,use] = p if whole else p[:,use]
    assert np.isfinite(z).all() and len(rows)==len(jobs)*len(GRID)
    fit = pd.DataFrame(rows,columns="h seed arm epoch train_f1 train_nll".split())
    fit.assign(arm="Hu").to_csv(dest/"fit.csv.gz",index=False)
    np.savez_compressed(dest/"predictions.npz",logits=z,epochs=pick.to_numpy(),seeds=seeds,
                        endpoints=["selected","30"],arm="Hu")
    print(ds,tag,f"{monotonic()-start:.0f}s complete",pick.to_dict(),flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",choices=["USC","MOT","REALDISP","PAMAP2"])
    ds = parser.parse_args().dataset
    if ds=="PAMAP2":
        pamap = HERE.parent/"external/pamap2"
        sys.path.insert(0,str(pamap))
        from fit import windows
        d,x = windows(write=False)
        pd.testing.assert_frame_equal(d.drop(columns="eval"),pd.read_csv(pamap/"results/index.csv"))
        train_one(ds,"tree",d,x,3)
    else:
        d,x = data() if ds=="REALDISP" else load_data(ds)
        if ds!="REALDISP":
            pd.testing.assert_frame_equal(d,pd.read_csv(FIRST/"results"/ds/"index.csv"))
        for tag in ("tree","deep"):
            train_one(ds,tag,d,x,6)
