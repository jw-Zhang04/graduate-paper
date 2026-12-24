"""Four paired GPU arms on a new person partition. Uses only the frozen common budget."""
from itertools import combinations
from time import perf_counter
import sys
import numpy as np
import pandas as pd

from budget import HERE, DS, FOLDS, base, data, solve, streams, torch, partition, extend, choose
from inner_fit import SEEDS, ce, forest, supervise, appearances, projected, teacher_parts
from allocation import total


def labels(t, e, ids):
    frame, group, _ = appearances(t,ids.ravel())
    w = ce.weights(t.person.values,t.y.values,e.shape[1])[ids]
    w = (w/w.sum(1,keepdims=True)).ravel()
    parts = teacher_parts(e,frame)
    p, _, s, err = projected(parts,frame,w)
    f, _, _, ferr = projected(parts,frame.assign(person=frame.fold),w)

    def rms(a):
        return np.sqrt(np.average((a*a).sum(1),weights=w))

    scale = rms(p-s)/rms(f-s)
    m = s + min(1,scale)*(f-s)
    q = dict(LS10=s, Fold=f, Dose=m, P2=p)
    if scale > 1:
        q["Pmatch"] = s + (p-s)/scale
    cast = {a:x.astype("float32") for a,x in q.items()}
    for x in cast.values():
        assert x.min()>0 and abs(x.sum(1,dtype=float)-1).max()<2e-7
    match = cast.get("Pmatch",cast["P2"])
    equal = abs(rms(match-s)-rms(cast["Dose"]-s))
    assert equal < 1e-7
    b = (total(f-s,group,w)/np.bincount(group,w)[:,None])[group]
    u = f-s-b
    np.testing.assert_allclose(rms(f-s)**2, rms(u)**2+rms(b)**2,atol=1e-12)
    v = p-s
    info = dict(alpha=scale, error=max(err,ferr), match_error=equal, Fold=rms(f-s), P2=rms(v),
                between=rms(b), within=rms(u), dose_within=min(1,scale)*rms(u),
                cosine=np.average((v*u).sum(1),weights=w)/(rms(v)*rms(u)),
                neg_pct=100*np.average((f-b).min(1)<0,weights=w))
    return cast,info


def teachers(d,raw):
    features = ce.train.teacher_features(raw)
    models = {}
    for a,b in combinations(FOLDS,2):
        ok = ~d.fold.isin([a,b])
        assert set(d.person[ok]).isdisjoint(d.person[~ok])
        models[a,b] = models[b,a] = forest(d[ok],features[ok])
    return models


def run(ds,parts,plan):
    tic = perf_counter()
    d,raw,x,ev,query = data(ds)
    pd.testing.assert_frame_equal(partition(ds,d,ev),parts[parts.ds==ds].reset_index(drop=True))
    models = teachers(d,raw)
    out,checks = {}, []
    for h in FOLDS:
        n = int(plan.loc[(ds,h),"steps"])
        keep, held = (d.fold!=h).to_numpy(), (ev.fold==h).to_numpy()
        t = d[keep].reset_index(drop=True)
        assert set(t.person).isdisjoint(ev.person[held])
        train, test = x[keep],query[held].cuda()
        pool = {v:models[h,v] for v in FOLDS if v!=h}
        k = t.y.nunique()
        for seed in SEEDS:
            sched = streams(train,h,seed,min(600,n),k)
            e = supervise(t,raw[keep],pool,h,seed,sched)
            q, info = labels(t,e,sched[1][0].cpu().numpy())
            sched, ix = extend(sched,n,h,seed)
            if n>600:
                q = {name:arr.reshape(600,-1,k)[ix].reshape(-1,k) for name,arr in q.items()}
            verify = h==0 and seed==SEEDS[0]
            _, z, _, audit = solve(train,t,test,h,seed,n,q,verify=verify,
                                   presentations=sched,criterion=base.soft_ce)
            checks.append(dict(ds=ds,h=h,seed=seed,steps=n,**info,**audit))
            out.update({f"fold{h}_{seed}_{arm}":a for arm,a in z.items()})
            print(ds,h,seed,n,"elapsed",round(perf_counter()-tic,1),flush=True)
    assert len(checks)==24 and len(out)==96+sum(c["alpha"]>1 for c in checks)
    np.savez_compressed(HERE/f"{ds}.npz",**out)
    pd.DataFrame(checks).to_csv(HERE/f"{ds}_audit.csv",index=False)


if __name__ == "__main__":
    parts = pd.read_csv(HERE/"folds.csv")
    plan = pd.read_csv(HERE/"steps.csv")
    pd.testing.assert_frame_equal(plan,choose(parts,pd.read_csv(HERE/"validation.csv.gz")))
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or DS:
            run(ds,parts,plan.set_index(["ds","h"]))
    torch.cuda.synchronize()
