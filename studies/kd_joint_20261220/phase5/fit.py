"""Same held recordings across person roles. Hf shares the scoring fold and action."""
import sys
from pathlib import Path
from itertools import combinations, repeat
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE/"results"
sys.path.insert(0,str(ROOT/"phase4"))
from train_hu import (load_data, teacher_features, teachers, name, shared, worker_args,
                      init_workers, run, read_models, SEEDS, GRID, FIRST, SECOND)
import numpy as np
import pandas as pd

ARMS = ("H","Hf","Hu","E")


def prepare(ds,tag,d,x,path):
    old,new = FIRST/"results"/ds,SECOND/"results"/ds
    test = d[d["eval"]].reset_index(drop=True)
    z,ref = read_models(tag,old,new,test)
    folds = range(d.fold.nunique())
    if tag=="tree":
        hints,q,_ = teachers(d,teacher_features(x))
        np.testing.assert_array_equal(q,ref)
        with np.load(old/"targets.npz") as a:
            for h in folds:
                np.testing.assert_array_equal(hints[h,],a[f"e_{h}"])
    else:
        with np.load(new/"teachers.npz") as a:
            hints = {s:a["e_"+name(s)] for n in (1,2) for s in combinations(folds,n)}
    checks = []
    for held,q in list(hints.items()):
        fit = d[~d["eval"] & ~d.fold.isin(held)]
        assert set(fit.person).isdisjoint(d.person[d.fold.isin(held)])
        assert len(q)==len(fit) and fit.groupby("person").fold.nunique().eq(1).all()
        # shared() groups by person and y. Use scorer-fold membership as its group key.
        hf,check = shared(q,fit.assign(person=fit.fold))
        hints[held,"Hf"] = hf
        checks.append((name(held),*check))
        if len(held)==1:
            hints[held,"Hu"],_ = shared(q,fit)
    pd.DataFrame(checks,columns=["held","windows","groups","max_error"]).to_csv(path/"checks.csv",index=False)
    return hints,test,z


def train(ds,tag,d,x):
    start = monotonic()
    path = OUT/ds/tag
    print(ds,tag,"preparing",flush=True)
    path.mkdir(parents=True,exist_ok=True)
    hints,test,z = prepare(ds,tag,d,x,path)
    previous = ROOT/"phase4/results"/ds/tag
    with np.load(previous/"predictions.npz") as a:
        np.testing.assert_array_equal(a["seeds"],SEEDS)
        np.testing.assert_array_equal(a["endpoints"],["selected","30"])
        hu,hu_ep = a["logits"],a["epochs"]
    cnt = d.groupby("fold").person.nunique()
    assert cnt.nunique()==1
    folds = range(len(cnt))
    if tag=="tree":
        pick = pd.read_csv(FIRST/"results"/ds/"per_arm.csv",index_col="h")[["H","E"]]
        assert pick.eq(30).all().all()
    else:
        pick = pd.read_csv(SECOND/"results"/ds/"selection.csv",index_col="h")[["H","E"]]
    with ProcessPoolExecutor(7,initializer=init_workers,initargs=worker_args(d,x,hints)) as pool:
        jobs = [(s,seed,None) for s in combinations(folds,2) for seed in SEEDS]
        rows = []
        for n,(batch,_,_) in enumerate(pool.map(run,jobs,repeat(("Hf",))),1):
            rows.extend(batch)
            if n%48==0 or n==len(jobs):
                print(ds,tag,f"{monotonic()-start:.1f}s validation {n}/{len(jobs)}",flush=True)
        cols = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows,columns=cols)
        assert len(val)==len(jobs)*2*len(GRID) and (val.h!=val.v).all()
        assert not val.duplicated(cols[:5]).any() and np.isfinite(val[cols[5:]]).all().all()
        val.to_csv(path/"inner.csv.gz",index=False)
        pick["Hf"] = val.groupby(["h","epoch"]).val_nll.mean().unstack().idxmin(axis=1)
        pick["Hu"] = hu_ep
        pick = pick[list(ARMS)]
        pick.to_csv(path/"selection.csv")
        jobs = [((h,),s,pick.loc[h].to_dict()) for h in folds for s in SEEDS]
        rows,raw = [],{}
        for job,(batch,pred,_) in zip(jobs,pool.map(run,jobs,repeat(ARMS)),strict=True):
            (h,),seed,_ = job
            i = SEEDS.index(seed)
            ix = test.index[test.fold==h]
            rows.extend(batch)
            scores = np.asarray(pred)
            assert np.isfinite(scores).all()
            for arm,j in [("H",1),("E",2)]:
                np.testing.assert_array_equal(scores[ARMS.index(arm),1][ix],z[i,j,1][ix])
                np.testing.assert_array_equal(scores[ARMS.index(arm),0][ix],z[i,j,2][ix])
            np.testing.assert_array_equal(scores[2][:,ix],hu[i][:,ix])
            raw[f"z_{h}_{seed}"] = scores[:,1]
            for j,m in enumerate(ARMS):
                if pick.loc[h,m]!=30:
                    raw[f"early_{h}_{seed}_{m}"] = scores[j,0]
            if seed==SEEDS[-1]:
                print(ds,tag,f"{monotonic()-start:.1f}s fold {h} matched",flush=True)
    trainlog = pd.DataFrame(rows,columns="h seed arm epoch train_f1 train_nll".split())
    assert len(rows)==len(jobs)*len(ARMS)*len(GRID)
    trainlog.to_csv(path/"fit.csv.gz",index=False)
    np.savez_compressed(path/"predictions.npz",**raw,arms=ARMS,seeds=SEEDS,epochs=pick.to_numpy())
    print(ds,tag,"finished",flush=True)


if __name__=="__main__":
    for dataset in ("USC","MOT"):
        index,waves = load_data(dataset)
        pd.testing.assert_frame_equal(index,pd.read_csv(FIRST/"results"/dataset/"index.csv"))
        assert index.groupby(["person","y","trial"])["eval"].nunique().eq(1).all()
        for teacher in ("tree","deep"):
            train(dataset,teacher,index,waves)
