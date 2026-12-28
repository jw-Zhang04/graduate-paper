"""Stage one. Each training-fold pair serves two disjoint inner validation assignments."""
from itertools import combinations
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "inner"
sys.path.insert(0, str(HERE.parent / "assumption_review_20261228"))
from controlled import base, tc, ce, DS, FOLDS, load, forest, rows, controls, torch
from inner_fit import SEEDS_IN


def scores(y, z, groups):
    k = z.shape[1]
    p = z.argmax(1)
    for person, ids in groups.items():
        mat = np.bincount(k*y[ids]+p[ids], minlength=k*k).reshape(k,k)
        assert mat.sum(1).min() > 0
        yield person, (200*mat.diagonal()/(mat.sum(0)+mat.sum(1))).mean()


def compare(ds, a, b, seed, t, x, raw, v, test, teachers):
    key = 20 + 10*a + b
    k = t.y.nunique()
    steps = {ep: round(ep*len(t)/96) for ep in (8,24)}
    full = tc.streams(x, key, seed, steps[24], k)
    teacher = tc.supervise(t, raw, {a:teachers[b], b:teachers[a]}, key, seed, full)
    people = v.groupby("person").indices
    folds = v.groupby("person").fold.first()
    val_y = v.y.to_numpy()
    record = []
    for epochs, n in steps.items():
        e = teacher[:96*n]
        ids = full[1][0][:n].cpu().numpy()
        _, w, one, beta = rows(t, ids, e)
        mass, lam, _ = controls(e, one, w, beta)
        q = dict(Hard=one.astype("float32"), LS10=(.9*one+.1/k).astype("float32"), Mass=mass["Mass"])
        assert np.unique(ids).size == len(t)
        for width in (1, .5, 2):
            net, items, rng = full if width == 1 else tc.streams(x, key, seed, n, k, width=width)
            assert all(torch.equal(items[i][:n], full[1][i][:n]) for i in (0,1))
            options = [(.001,.15),(.003,.15)]
            if epochs == 24 and width == .5:
                options.append((.003,0.))
            for lr, drop in options:
                masks = items[2][:n] if drop else torch.ones_like(items[2][:n])
                rate = lr*(.55+.45*np.cos(np.pi*np.arange(n)/(n-1)))
                sched = net, [items[0][:n],items[1][:n],masks,torch.tensor(rate,device="cuda",dtype=torch.float32)], rng
                def save(arm, step, z):
                    for person, f in scores(val_y, z, people):
                        vf = int(folds.loc[person])
                        h, = set(FOLDS)-{a,b,vf}
                        record.append((ds,a,b,h,vf,person,seed,width,epochs,n,lr,drop,
                                       "CE" if arm=="Hard" else arm, step,f,lam if arm=="Mass" else 0))
                obs = {round(n*j/4): lambda arm, model, j=j: save(arm,j,base.predict(model,test))
                       for j in (1,2,3)}
                _, final, _, _ = tc.solve(x,t,test,key,seed,n,q,presentations=sched,
                                          criterion=base.soft_ce,width=width,observers=obs)
                for arm, z in final.items():
                    save(arm,4,z)
    assert len(record) == 13*3*4*len(people)
    return pd.DataFrame(record,columns="ds a b h v person seed width epochs steps lr dropout arm quarter F1 lam".split())


def run(ds):
    d, raw, x, ev, query = load(ds)
    features = ce.train.teacher_features(raw)
    teachers = {i:forest(d[d.fold==i],features[d.fold==i]) for i in FOLDS}
    for a,b in combinations(FOLDS,2):
        keep, val = d.fold.isin([a,b]).values, ~ev.fold.isin([a,b]).values
        t,v = d[keep].reset_index(drop=True),ev[val].reset_index(drop=True)
        assert set(t.person).isdisjoint(v.person) and t.groupby("person").fold.nunique().max()==1
        for seed in SEEDS_IN:
            dest = OUT / f"{ds}_{a}{b}_{seed}.csv.gz"
            if dest.exists():
                continue
            start = perf_counter()
            frame = compare(ds,a,b,seed,t,x[keep],raw[keep],v,query[val].cuda(),teachers)
            tmp = dest.with_suffix(".partial")
            frame.to_csv(tmp,compression="gzip",index=False)
            tmp.replace(dest)
            print(dest.name, "39 fits", round(perf_counter()-start,1), "seconds",flush=True)


if __name__ == "__main__":
    base.setup()
    OUT.mkdir(exist_ok=True)
    assert tuple(SEEDS_IN)==(24101,24102)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in DS:
            run(ds)
    torch.cuda.synchronize()
