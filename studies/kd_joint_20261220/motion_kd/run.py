"""Paired MotionSense study, using the archived dense CE implementation and splits."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"base_ce/compact"))
import pools
import retrain as ce
from inputs import teacher_features

OUT = HERE/"results"
BASE = pools.OUT/"MOT"
ARMS = ("CE","D","H","E")
FOLDS = range(4)


def targets(d, acc):
    ids, raw = pools.trials("MOT",d,with_gyro=True)
    pd.testing.assert_frame_equal(ids,d[ids.columns])
    np.testing.assert_array_equal(acc,raw[:,:,:3])
    assert raw.shape==(13952,100,6) and np.isfinite(raw).all()
    return build_targets(d,raw,OUT)


def build_targets(d,raw,dest):
    # Every recording is available within the training people only.
    k = d.y.nunique()
    hints, ref, ledger = ce.train.teachers(d,teacher_features(raw),person_cv=True)
    rows, arrays = [], {"reference":ref}
    y, u, fold = d.y.to_numpy(), d.person.to_numpy(), d.fold.to_numpy()
    for names,j,nfit,nscore in ledger:
        held = tuple(map(int,names.split(","))) if names else ()
        train = ~np.isin(fold,(*held,j))
        assert j not in held and train.sum()==nfit and (fold==j).sum()==nscore
        assert not np.intersect1d(u[train],u[~train]).size
        rows.append(("-".join(map(str,held)),j,nfit,nscore," ".join(map(str,np.unique(u[train])))))
    pd.DataFrame(rows,columns="excluded scored_fold fit_windows scored_windows fit_people".split()).to_csv(
        dest/"teachers.csv",index=False)
    diagnostics = []
    for held,e in hints.items():
        use = ~np.isin(fold,held)
        a = y[use]
        w = ce.weights(u[use],a,k)
        shared = np.stack([np.average(e[a==c],weights=w[a==c],axis=0) for c in range(k)])
        m = shared[a]
        idx = np.arange(len(a)), a
        p = e[idx]
        h = m*((1-p)/(1-m[idx]))[:,None]
        h[idx] = p
        np.testing.assert_array_equal(h[idx],p)
        err = 0.
        for arm,t in (("D",m),("H",h),("E",e)):
            assert np.isfinite(t).all() and t.min()>0
            np.testing.assert_allclose(t.sum(1),1,rtol=0,atol=1e-12)
            for c in range(k):
                avg = np.average(t[a==c],weights=w[a==c],axis=0)
                err = max(err,float(abs(avg-shared[c]).max()))
            arrays[key(held,arm)] = t.astype("float32")
        assert err<1e-12
        diagnostics.append((key(held,""),len(a),len(np.unique(u[use])),err))
    pd.DataFrame(diagnostics,columns="held windows people max_mean_error".split()).to_csv(
        dest/"targets.csv",index=False)
    np.savez_compressed(dest/"targets.npz",**arrays)
    return arrays


def votes(d, source=OUT):
    # A teacher excluding folds h and j scored BOTH folds in one fit (phase1/train.py).
    ledger = pd.read_csv(source/"teachers.csv", dtype=str, keep_default_na=False)
    fit = {(r.excluded, int(r.scored_fold)): r.fit_people for r in ledger.itertuples()}
    counts = np.zeros((len(d), d.y.nunique()), dtype=int)
    with np.load(source/"targets.npz") as archive:
        ref = archive["reference"].astype(float)
        for j in range(4):
            ix = d.index[d.fold != j]
            for h in set(range(4)) - {j}:
                participants = fit[str(h), j]
                assert participants == fit[str(j), h]
                assert set(map(int, participants.split())) == set(d.person[~d.fold.isin([h, j])])
            pred = archive[f"E{j}"]
            assert np.all((pred == pred.max(1, keepdims=True)).sum(1) == 1)
            counts[ix, pred.argmax(1)] += 1
    assert (counts.sum(1) == 3).all()
    counts[d.index, d.y] = 0
    return ref, counts.max(1), counts.argmax(1)


def key(held,arm):
    return arm+"".join(map(str,held))


def fit(job):
    held,seed,arm,stop,anchor = job
    masks = ce.train.tensors[4]
    soft = None if arm=="CE" else masks[key(held,arm)]
    return ce.job(("MOT",held,seed,"dense",stop,anchor),soft=soft,save_dir=OUT/arm)


def run():
    start = monotonic()
    for arm in ARMS:
        (OUT/arm).mkdir(parents=True,exist_ok=True)
    d,acc = pools.build("MOT",verify=True)
    d["eval"] = False
    assert d.score.sum()==1381 and d.groupby("fold").person.nunique().tolist()==[6]*4
    masks = dict(dense=np.ones(len(d),bool),score=d.score.to_numpy())
    masks.update(targets(d,acc))
    print("teachers ready",round(monotonic()-start),flush=True)
    args = ce.worker_args(d,acc,masks)
    with ProcessPoolExecutor(8,initializer=ce.init_workers,initargs=args) as workers:
        jobs = [(p,s,a,None,None) for p in combinations(FOLDS,2) for s in ce.INNER for a in ARMS]
        rows = []
        for i,((_,_,arm,_,_),(r,_)) in enumerate(zip(jobs,workers.map(fit,jobs),strict=True),1):
            rows.extend((h,v,s,arm,t,f,l) for h,v,s,_,t,f,l in r)
            if i%8==0:
                print("inner",i,len(jobs),round(monotonic()-start),flush=True)
        val = pd.DataFrame(rows,columns="h v seed arm step f1 nll".split())
        assert len(val)==len(jobs)*36 and np.isfinite(val[["f1","nll"]]).all().all()
        assert val.h.ne(val.v).all() and not val.duplicated(list(val.columns[:5])).any()
        val.to_csv(OUT/"inner.csv.gz",index=False)
        curve = val.groupby(["h","arm","step"],as_index=False)[["f1","nll"]].mean()
        feasible = curve[curve.step*96>=len(d)]
        best = feasible.sort_values(["nll","step"]).drop_duplicates(["h","arm"])
        stops = best.pivot(index="h",columns="arm",values="step")
        np.testing.assert_array_equal(stops.CE,[400,600,350,300])
        print("steps",stops.to_dict("index"),flush=True)
        curve.to_csv(OUT/"curves.csv",index=False)
        stops.to_csv(OUT/"stops.csv",index_label="fold")
        jobs = [((h,),s,a,int(stops.at[h,a]),int(stops.CE[h]))
                for h in FOLDS for s in ce.SEEDS for a in ARMS]
        fits, logits = [], {}
        with np.load(BASE/"logits.npz") as base:
            # Gate the remaining fits on exact CE replay at fold 0 and a complete matched quartet.
            for group in (jobs[:4],jobs[4:]):
                for job,(stats,out) in zip(group,workers.map(fit,group),strict=True):
                    (h,),seed,arm,step,common = job
                    assert set(out)=={step,common}
                    if arm=="CE":
                        np.testing.assert_array_equal(out[step],base[f"{h}_{seed}_dense_{step}"])
                    for t,z in out.items():
                        assert np.isfinite(z).all()
                        logits[f"{h}_{seed}_{arm}_{t}"] = z
                    fits.extend((h,seed,arm,t,n,f,l) for _,_,_,t,n,f,l in stats)
                    if len(group)==4 or (seed==ce.SEEDS[-1] and arm=="E"):
                        print("checked",h,seed,arm,round(monotonic()-start),flush=True)
        pd.DataFrame(fits,columns="h seed arm step windows train_f1 train_nll".split()).to_csv(
            OUT/"fit.csv",index=False)
        np.savez_compressed(OUT/"logits.npz",**logits)
    print("complete",len(jobs),"fits",len(logits),"checkpoints",round(monotonic()-start),flush=True)


if __name__=="__main__":
    run()
