"""Train one locked six-fold experiment. No outer scores enter selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, repeat
from time import monotonic

from references import OUT, data
from train import GRID, SEEDS, init_workers, run, worker_args
from reverse import balance
from teacher import name

import numpy as np
import pandas as pd

KD = ("D","H","Rb","E","SU")
LS = ("LS0.05","LS0.10","LS0.20")
FIELDS = ["train_f1","train_nll","val_f1","val_nll"]


def prepare(path,d,folds):
    hints,audit = {},[]
    with np.load(path/"teachers.npz") as saved:
        for size in (1,2):
            for held in combinations(folds,size):
                fit = d[~d.fold.isin(held)]
                assert set(fit.person).isdisjoint(d.person[d.fold.isin(held)])
                q = saved["e_"+name(held)]
                assert q.shape == (len(fit),33) and np.isfinite(q).all()
                hints[held] = q
                hints[held,"Rb"],check = balance(q,fit.y.to_numpy())
                audit.extend((name(held),size,*row) for row in check)
    cols = "held size y n steps mean_error odds_error raw_mean_tv correction_tv rival_changes".split()
    pd.DataFrame(audit,columns=cols).to_csv(path/"targets.csv",index=False)
    return hints


def select(val,counts):
    # The validation folds have two or three people, so weight by person.
    weights = val.v.map(counts)
    keys = [val.h,val.arm,val.epoch]
    curve = (val[FIELDS].mul(weights,axis=0).groupby(keys).sum()
             .div(weights.groupby(keys).sum(),axis=0)).reset_index()
    curve["method"] = curve.arm.where(~curve.arm.isin(LS),"LS")
    best = (curve.sort_values(["val_nll","epoch","arm"]).drop_duplicates(["h","method"])
            .sort_values(["h","method"]).reset_index(drop=True))
    return curve,best


def main(tag,workers):
    t = monotonic()
    d,x = data()
    path = OUT/tag
    counts = d.groupby("fold").person.nunique()
    folds = range(len(counts))
    hints = prepare(path,d,folds)
    args = worker_args(d,x,hints)
    arms = KD+("CE",*LS) if tag=="tree" else KD
    methods = KD+("CE","LS") if tag=="tree" else KD
    print(tag,"inputs ready",len(d),"windows,",len(arms),"inner arms",flush=True)
    with ProcessPoolExecutor(workers,initializer=init_workers,initargs=args) as pool:
        jobs = [(s,seed,None) for s in combinations(folds,2) for seed in SEEDS]
        rows = []
        for n,(batch,_,_) in enumerate(pool.map(run,jobs,repeat(arms)),1):
            rows.extend(batch)
            if n%6==0:
                print(tag,f"{monotonic()-t:.0f}s inner {n}/{len(jobs)}",flush=True)
        cols = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows,columns=cols)
        assert (val.h!=val.v).all() and len(val)==len(jobs)*2*len(GRID)*len(arms)
        assert not val.duplicated(cols[:5]).any() and np.isfinite(val[FIELDS]).all().all()
        val.to_csv(path/"inner.csv.gz",index=False)
        curve,best = select(val,counts)
        assert len(best)==len(folds)*len(methods)
        curve.to_csv(path/"curves.csv",index=False)
        best.to_csv(path/"selection.csv",index=False)
        print(tag,"internal selections",best.pivot(index="h",columns="method",values="epoch"),
              best.loc[best.method=="LS","arm"].tolist(),flush=True)

        jobs,selected = [],[]
        for h in folds:
            choice = best[best.h==h].set_index("method").loc[list(methods)]
            pick = dict(zip(choice.arm,choice.epoch))
            for seed in SEEDS:
                jobs.append(((h,),seed,pick))
                selected.append(tuple(choice.arm))
        z = np.full((len(SEEDS),len(methods),2,len(d),33),np.nan,dtype="float32")
        rows, donors = [],{}
        for n,(job,result) in enumerate(zip(jobs,pool.map(run,jobs,selected),strict=True),1):
            (h,),seed,pick = job
            batch,pred,source = result
            rows.extend(batch)
            use = d.fold.to_numpy()==h
            z[SEEDS.index(seed)][:,:,use,:] = np.asarray(pred)
            donors[f"su_{h}_{seed}"] = source
            if n%6==0:
                print(tag,f"{monotonic()-t:.0f}s refit {n}/{len(jobs)}",flush=True)
    assert len(rows)==len(jobs)*len(methods)*len(GRID) and np.isfinite(z).all()
    pd.DataFrame(rows,columns="h seed arm epoch train_f1 train_nll".split()).to_csv(
        path/"fit.csv.gz",index=False)
    np.savez_compressed(path/"predictions.npz",logits=z,methods=methods,seeds=SEEDS,
                        endpoints=["selected","30"],**donors)
    print(tag,f"{monotonic()-t:.0f}s saved",z.shape,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("teacher",choices=["tree","deep"])
    cli.add_argument("--workers",type=int,default=4)
    args = cli.parse_args()
    main(args.teacher,args.workers)
