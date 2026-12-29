"""Fixed-budget trees and paired CNNs. Save logits without reading outer scores."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import sys
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from validation_20261229.teachers import DATA, FOLDS, HERE, RUN, ce, fit_tree, load, partition, torch, transformed, view
from controlled import base, tc, SEEDS
sys.path.insert(0, str(HERE.parent))
from capacity_review_20261229.train import labels

OUT = RUN / "fixed"
LENGTHS = (1200, 2400)
WIDTHS = (1, 2)


def targets(t, ids, e, owner):
    q = labels(t, ids, e[6], owner)
    q3 = labels(t, ids, e[3], owner)
    for arm in ("Prior", "SFixed"):
        q[arm+"6"] = q.pop(arm)
        q[arm+"3"] = q3[arm]
    y = t.y.to_numpy()[ids.ravel()]
    k = e[6].shape[1]
    centers = q["Prior6"][[np.flatnonzero(y==j)[0] for j in range(k)]]
    np.testing.assert_array_equal(centers[y], q["Prior6"])
    wrong = ~np.eye(k,dtype=bool)
    for shift in range(1,k-1):
        p = centers.copy()
        p[wrong] = np.roll(centers[wrong].reshape(k,k-1), shift, axis=1).ravel()
        np.testing.assert_array_equal(np.sort(p,axis=1), np.sort(centers,axis=1))
        np.testing.assert_array_equal(p.diagonal(),centers.diagonal())
        q[f"Rot{shift}"] = p[y]
    return q


def score_stream(t, sub, models, raw, h, seed, sched):
    ids, wave, _ = transformed(raw,h,seed,sched)
    feats = ce.train.teacher_features(wave)
    del wave
    e = {axis:np.full((len(ids), t.y.nunique()), np.nan, dtype="float32") for axis in (3,6)}
    for j in FOLDS:
        take = sub[ids]==j
        for axis, cols in [(3,32),(6,64)]:
            q = models[j,cols].predict_proba(feats[take,:cols])
            e[axis][take] = ce.train.soften(q.astype("float32"))
    assert all(np.isfinite(z).all() and z.min()>0 for z in e.values())
    return e


def path(ds,h,s,n,w):
    return OUT / f"{ds}_{h}_{s}_{n}_w{w}.npz"


def fit(ds,h,seed,t,train,raw,v,test,sub,owner,models,mixed):
    start = perf_counter()
    k = t.y.nunique()
    full = tc.streams(train,h,seed,max(LENGTHS),k)
    e = score_stream(t,sub,models,raw,h,seed,full)
    wide = tc.streams(train,h,seed,max(LENGTHS),k,width=2)
    assert all(torch.equal(full[1][i],wide[1][i]) for i in (0,1))
    for n in LENGTHS:
        ids = full[1][0][:n].cpu().numpy()
        assert np.unique(ids).size==len(t)
        q = targets(t,ids,{a:z[:ids.size] for a,z in e.items()},owner)
        rate = .003*(.55+.45*np.cos(np.pi*np.arange(n)/(n-1)))
        for w, (net, items, rng) in zip(WIDTHS,(full,wide)):
            dest = path(ds,h,seed,n,w)
            if dest.exists():
                continue
            sched = net, [a[:n] for a in items[:3]]+[torch.tensor(rate,device="cuda",dtype=torch.float32)], rng
            # The first target is named Hard so the shared solver uses soft CE for every arm.
            weights,z,train_z,check = tc.solve(train,t,test,h,seed,n,q,presentations=sched,
                width=w,criterion=base.soft_ce,verify=(ds==DATA[0] and h==0 and seed==SEEDS[0] and n==1200))
            assert z.keys()==q.keys() and all(m.shape==(len(v),k) and np.isfinite(m).all() for m in z.values())
            del weights,train_z
            z["CE"] = z.pop("Hard")
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(tmp,person=v.person.to_numpy(),y=v.y.to_numpy(),mixed=mixed,**z)
            tmp.replace(dest)
            print(dest.name, len(z), "fits", round(perf_counter()-start,1), "s",check,flush=True)


def run(ds, lock):
    d, raw, x, ev, query = load(ds)
    for h in FOLDS:
        seeds = [s for s in SEEDS if any(not path(ds,h,s,n,w).exists() for n in LENGTHS for w in WIDTHS)]
        if not seeds:
            continue
        keep, held = d.fold.ne(h).to_numpy(), ev.fold.eq(h).to_numpy()
        t,v = d[keep].reset_index(drop=True),ev[held].reset_index(drop=True)
        assert set(t.person).isdisjoint(v.person)
        mixed = int(lock.loc[(ds,h),"use_extra"])
        assert t.person.nunique()==lock.loc[(ds,h),"n"]
        sub = partition(ds,t)
        train, six, test = x[keep], raw[keep], query[held].cuda()
        feats = ce.train.teacher_features(six)
        extra = view(six,train,t.y.nunique(),40+h,24800) if mixed else None
        owner = tc.groups(t.assign(fold=sub),feats[:,:32],DATA.index(ds))["Signal"]
        with ThreadPoolExecutor(4) as pool:
            jobs = {(j,c):pool.submit(fit_tree,t,sub,feats,extra,j,c) for j in FOLDS for c in (32,64)}
            models = {key:job.result() for key,job in jobs.items()}
        pd.DataFrame(dict(person=t.person,fold=t.fold,teacher_sub=sub)).drop_duplicates().to_csv(
            RUN/f"pool_{ds}_{h}.csv",index=False)
        for seed in seeds:
            fit(ds,h,seed,t,train,six,v,test,sub,owner,models,mixed)


if __name__=="__main__":
    base.setup()
    lock = pd.read_csv(HERE/"teacher_lock.csv").set_index(["ds","h"],verify_integrity=True)
    assert len(lock)==16 and lock.use_extra.eq((lock.mixed_fit<lock.raw_fit).astype(int)).all()
    assert tuple(SEEDS)==(9101,9102,9103,9201,9202,9203)
    OUT.mkdir(parents=True,exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in DATA:
            run(ds,lock)
    torch.cuda.synchronize()
    print("fixed complete",flush=True)
