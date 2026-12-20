"""Fit exactly one new target and record frozen logits for the loss identity."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, repeat
from time import monotonic
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE/"results"
PAM = ROOT/"external/pamap2"
sys.path.insert(0,str(ROOT/"phase4"))
from train_hu import (FIRST, SECOND, REAL, SEEDS, GRID, data, load_data, init_workers,
                      worker_args, run, teachers, teacher_features, select, name)
from train import make_targets
from subject_targets import project
import numpy as np
import pandas as pd

SETS = ("USC","MOT","REALDISP","PAMAP2")
ARMS = ("H","E","P")


def inputs(ds):
    if ds=="REALDISP":
        return data()
    if ds=="PAMAP2":
        sys.path.insert(0,str(PAM))
        from fit import windows
        d,x = windows(write=False)
        pd.testing.assert_frame_equal(d.drop(columns="eval"),pd.read_csv(PAM/"results/index.csv"))
        return d,x
    d,x = load_data(ds)
    pd.testing.assert_frame_equal(d,pd.read_csv(FIRST/"results"/ds/"index.csv"))
    return d,x


def target_path(ds,tag):
    if ds=="REALDISP":
        return REAL/tag/"teachers.npz"
    if ds=="PAMAP2":
        return PAM/"results/teachers.npz"
    if tag=="tree":
        return FIRST/"results"/ds/"targets.npz"
    return SECOND/"results"/ds/"teachers.npz"


def audit(q,p,y,u):
    h = make_targets(y,u,q,np.random.default_rng(0))[0]["H"]
    np.testing.assert_array_equal(p[np.arange(len(p)),y],q[np.arange(len(q)),y])
    np.testing.assert_allclose(p.sum(1),1,atol=2e-12,rtol=0)
    # A within-row log shift minus the shift of one other column must be group-constant.
    log_shift = np.log(p/q)
    log_shift -= log_shift[np.arange(len(p)),(y+1)%p.shape[1]][:,None]
    log_shift[np.arange(len(p)),y] = 0.
    _,first,g = np.unique(np.column_stack([u,y]),axis=0,return_index=True,return_inverse=True)
    odds = np.abs(log_shift-log_shift[first[g]]).max()
    residual = np.zeros((len(first),q.shape[1]))
    np.add.at(residual,g,p-h)
    assert odds<1e-9 and abs(residual).max()<1e-10
    def kl(a,b):
        return np.mean(np.sum(a*np.log(a/b),axis=1))
    total,left,removed = kl(h,q),kl(h,p),kl(p,q)
    assert abs(total-left-removed)<1e-10
    return len(p),len(first),abs(residual).max(),odds,total,left,removed


def targets(ds,tag,d,x,dest):
    folds = range(d.fold.nunique())
    source = target_path(ds,tag)
    with np.load(source) as saved:
        if tag=="tree" and ds!="REALDISP":
            pooled,_,_ = teachers(d,teacher_features(x),person_cv=ds=="PAMAP2")
            for h in folds:
                np.testing.assert_array_equal(pooled[h,],saved[f"e_{h}"])
        else:
            pooled = {s:saved["e_"+name(s)] for n in (1,2) for s in combinations(folds,n)}
    rows = []
    for held,q in list(pooled.items()):
        fit = d[~d["eval"]&~d.fold.isin(held)]
        assert set(fit.person).isdisjoint(d.person[d.fold.isin(held)])
        y,u = fit.y.to_numpy(),fit.person.to_numpy()
        p = project(q,y,u)
        rows.append((name(held),*audit(q,p,y,u)))
        pooled[held,"P"] = p
    pd.DataFrame(rows,columns="held n groups sum_error log_odds_error KL_HE KL_HP KL_PE".split()
                 ).to_csv(dest/"target_checks.csv",index=False)
    return pooled


def train_one(ds,t,d,x,workers=7):
    start = monotonic()
    seeds = SEEDS[:3] if ds=="PAMAP2" else SEEDS
    dest = OUT/ds/t
    dest.mkdir(parents=True,exist_ok=True)
    print(ds,t,"preparing",flush=True)
    hints = targets(ds,t,d,x,dest)
    args = worker_args(d,x,hints)
    # Evaluation mode only. Prefix = development recordings, suffix = held trials.
    args = (*args[:-1], np.concatenate([args[0],args[-1]]))
    n = len(args[0])
    counts = d.groupby("fold").person.nunique()
    folds = range(len(counts))
    with ProcessPoolExecutor(workers,initializer=init_workers,initargs=args) as pool:
        jobs = [(s,seed,None) for s in combinations(folds,2) for seed in seeds]
        rows = []
        for i,(batch,_,_) in enumerate(pool.map(run,jobs,repeat(("P",))),1):
            rows.extend(batch)
            if i%36==0 or i==len(jobs):
                print(ds,t,i,len(jobs),"inner",round(monotonic()-start,1),flush=True)
        cols = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows,columns=cols)
        assert len(val)==len(jobs)*2*len(GRID) and val.h.ne(val.v).all()
        assert not val.duplicated(cols[:5]).any() and np.isfinite(val[cols[5:]]).all().all()
        val.to_csv(dest/"inner.csv.gz",index=False)
        curve,best = select(val,counts)
        pick = best.set_index("h").epoch
        curve.assign(selected=curve.h.map(pick)).to_csv(dest/"selection.csv",index=False)
        jobs = [((h,),seed,dict(H=30,E=30,P=int(pick[h]))) for h in folds for seed in seeds]
        rows,raw = [],{}
        for job,(batch,preds,_) in zip(jobs,pool.map(run,jobs,repeat(ARMS)),strict=True):
            (h,),seed,_ = job
            rows.extend(batch)
            a = np.asarray(preds)
            assert a.shape==(3,2,len(d),d.y.nunique()) and np.isfinite(a).all()
            # Save training scores to separate reward for fixed offsets from within-group changes.
            raw[f"fit_{h}_{seed}"] = a[:,1,:n][:,args[3]!=h]
            ev = np.arange(n,len(d)) if n<len(d) else np.flatnonzero(args[3]==h)
            raw[f"z_{h}_{seed}"] = a[:,1][:,ev]
            if pick[h]!=30:
                raw[f"early_{h}_{seed}"] = a[2,0,ev]
            if seed==seeds[-1]:
                print(ds,t,h,"outer",round(monotonic()-start,1),flush=True)
    assert len(rows)==len(jobs)*len(ARMS)*len(GRID)
    pd.DataFrame(rows,columns="h seed arm epoch train_f1 train_nll".split()).to_csv(
        dest/"fit.csv.gz",index=False)
    np.savez_compressed(dest/"predictions.npz",**raw,arms=ARMS,seeds=seeds,epochs=pick.to_numpy())
    print(ds,t,"done",pick.to_dict(),flush=True)


if __name__=="__main__":
    for ds in SETS:
        d,x = inputs(ds)
        for teacher in ("tree","deep") if ds!="PAMAP2" else ("tree",):
            train_one(ds,teacher,d,x)
