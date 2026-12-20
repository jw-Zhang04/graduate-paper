"""Complete D,H,E with a fourth target whose true probability is class-constant."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, repeat
from time import monotonic

from teacher import FIRST, HERE, load_data, name
from inputs import teacher_features
from train import GRID, SEEDS, init_workers, run, teachers, worker_args

import numpy as np
import pandas as pd

OUT = HERE/"order"


def balance(q, y):
    """Keep column means and between-window contrasts of all non-target log ratios."""
    assert len(q) == len(y) and (q > 0).all()
    r = np.empty_like(q)
    checks = []
    for c in range(q.shape[1]):
        rows = y == c
        other = np.arange(q.shape[1]) != c
        x = q[rows][:,other]
        d = q[rows].mean(0)
        raw = (1-d[c])*x/x.sum(1,keepdims=True)
        z = raw.copy()
        for step in range(1,1001):
            z *= d[other]/z.mean(0)
            z *= (1-d[c])/z.sum(1,keepdims=True)
            err = np.abs(z.mean(0)-d[other]).max()
            if err < 1e-12:
                break
        else:
            raise RuntimeError(f"Column imbalance for class {c}: {err}")
        r[rows,c] = d[c]
        r[np.ix_(rows,other)] = z
        # Subtract one reference class and one reference window to check all odds contrasts.
        change = np.log(z/x)
        delta = change-change[:,[0]]
        odds_err = np.abs(delta-delta[[0]]).max()
        assert odds_err < 1e-10
        np.testing.assert_allclose(r[rows].mean(0),d,rtol=0,atol=1e-12)
        checks.append((c,len(x),step,err,odds_err,abs(raw.mean(0)-d[other]).sum()/2,
                       abs(z-raw).sum(1).mean()/2,(x.argmax(1)!=z.argmax(1)).sum()))
    np.testing.assert_allclose(r.sum(1),1,rtol=0,atol=1e-12)
    assert (r>0).all()
    return r, checks


def prepare(ds, tag, d, raw, dest):
    old, new = FIRST/"results"/ds, HERE/"results"/ds
    folds = range(d.fold.nunique())
    if tag == "tree":
        scores, reference, _ = teachers(d,teacher_features(raw))
        with np.load(old/"targets.npz") as last, np.load(old/"predictions.npz") as pred:
            np.testing.assert_array_equal(reference,pred["reference"])
            for h in folds:
                np.testing.assert_array_equal(scores[h,],last[f"e_{h}"])
    else:
        with np.load(new/"teachers.npz") as data:
            scores = {s:data["e_"+name(s)] for size in (1,2) for s in combinations(folds,size)}
    dev = d[~d["eval"]]
    hints, audit = {}, []
    for held, q in scores.items():
        fit = dev[~dev.fold.isin(held)]
        assert set(fit.person).isdisjoint(d.loc[d.fold.isin(held),"person"])
        hints[held], check = balance(q,fit.y.to_numpy())
        audit.extend((name(held),len(held),*row) for row in check)
    cols = "held size y n steps mean_error odds_error raw_mean_tv correction_tv rival_changes".split()
    frame = pd.DataFrame(audit,columns=cols)
    frame.to_csv(dest/"balance.csv",index=False)
    print(ds,tag,"checked",len(hints),"pools, max errors",frame[["mean_error","odds_error"]].max().to_dict(),flush=True)
    return hints


def train_one(ds,tag,d,raw,workers):
    start = monotonic()
    dest = OUT/ds/tag
    dest.mkdir(parents=True,exist_ok=True)
    hints = prepare(ds,tag,d,raw,dest)
    test = d.fold[d["eval"]].to_numpy()
    folds = range(d.fold.nunique())
    args = worker_args(d,raw,hints)
    # The E branch of the original trainer consumes the supplied target matrix unchanged.
    with ProcessPoolExecutor(workers,initializer=init_workers,initargs=args) as pool:
        jobs = [(s,seed,None) for s in combinations(folds,2) for seed in SEEDS]
        rows = []
        for n,(batch,_,_) in enumerate(pool.map(run,jobs,repeat(("E",))),1):
            rows.extend(batch)
            if n%36==0 or n==len(jobs):
                print(ds,tag,f"{monotonic()-start:.0f}s inner {n}/{len(jobs)}",flush=True)
        cols = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows,columns=cols).drop(columns="arm")
        assert len(val)==len(jobs)*2*len(GRID) and (val.h!=val.v).all()
        assert not val.duplicated(["h","v","seed","epoch"]).any() and np.isfinite(val).all().all()
        val.to_csv(dest/"inner.csv.gz",index=False)
        path = val.groupby(["h","epoch"]).val_nll.mean().unstack()
        pick = path.idxmin(axis=1)
        path.assign(selected=pick).to_csv(dest/"selection.csv")
        jobs = [((h,),s,int(pick[h])) for h in folds for s in SEEDS]
        logits = np.full((len(SEEDS),2,len(test),d.y.nunique()),np.nan,dtype="float32")
        rows = []
        for job,(batch,preds,_) in zip(jobs,pool.map(run,jobs,repeat(("E",))),strict=True):
            (h,),seed,_ = job
            rows.extend(batch)
            use = test==h
            logits[SEEDS.index(seed)][:,use] = np.asarray(preds[0])[:,use]
    assert np.isfinite(logits).all() and len(rows)==len(jobs)*len(GRID)
    fit = pd.DataFrame(rows,columns="h seed arm epoch train_f1 train_nll".split())
    fit.drop(columns="arm").to_csv(dest/"fit.csv.gz",index=False)
    np.savez_compressed(dest/"predictions.npz",logits=logits,epochs=pick.to_numpy(),
                        seeds=SEEDS,endpoints=["per_arm","30"],arm="Rb")
    print(ds,tag,f"{monotonic()-start:.0f}s refit complete",pick.to_dict(),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",choices=["USC","MOT"])
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    index, waves = load_data(args.dataset)
    pd.testing.assert_frame_equal(index,pd.read_csv(FIRST/"results"/args.dataset/"index.csv"))
    for teacher in ("tree","deep"):
        train_one(args.dataset,teacher,index,waves,args.workers)
