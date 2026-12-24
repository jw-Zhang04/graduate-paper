"""Same frozen splits, teachers and GPU streams as matched_fit. Only replace the grouping."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import pandas as pd

from partitions import VIRTUAL, groups, mass_groups, purity
HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0,str(M))
from matched_fit import (DS, FOLDS, SEEDS, base, data, teachers, ce, streams, extend, solve, supervise,
                         projected, teacher_parts, torch, partition, total, choose)


def targets(t, fixed, ids, e, dataset, h, seed, prev):
    w = ce.weights(t.person.values,t.y.values,e.shape[1])[ids]
    w = (w/w.sum(1,keepdims=True)).ravel()
    ids = ids.ravel()
    exposure = np.bincount(ids,weights=w,minlength=len(t))
    assert exposure.min()>0
    fr = t.iloc[ids].reset_index(drop=True)
    parts = teacher_parts(e,fr)
    real = fr.groupby(["person","y"]).ngroup().to_numpy()
    mass = np.bincount(real,weights=w)
    def rms(x):
        return np.sqrt(np.average((x*x).sum(1),weights=w))
    owners = {name:fixed[name] for name in VIRTUAL if name!="Mass"}
    owners["Mass"] = mass_groups(t,exposure,dataset,h,seed)
    owners.update(Real=t.person.values,Base=t.fold.values)
    labels,stats = {},{}
    for arm,owner in owners.items():
        frame = fr.assign(person=owner[ids])
        q,_,s,err = projected(parts,frame,w)
        labels[arm] = q
        if arm=="Base":
            mix,dev = 0.,np.nan
        else:
            mix = purity(t,exposure,owner)
            g = frame.groupby(["person","y"]).ngroup().to_numpy()
            dev = abs(np.bincount(g,weights=w)/mass-1).max()
        stats[arm] = dict(rms=rms(q-s),purity=mix,mass_max=dev,mean_err=err)
    if seed==SEEDS[0]:
        relabel,_,_,_ = projected(parts,fr.assign(person=fixed["Rename"][ids]),w)
        np.testing.assert_allclose(relabel,labels["Real"],rtol=0,atol=1e-10)
    np.testing.assert_allclose([stats["Real"]["rms"],stats["Base"]["rms"]],
                               [prev.P2,prev.Fold],rtol=0,atol=1e-10)
    common = min(a["rms"] for a in stats.values())
    cast = {}
    for arm,q in labels.items():
        scale = common/stats[arm]["rms"]
        z = q if scale==1 else s+scale*(q-s)
        b = total(z-s,real,w)/mass[:,None]
        a = z.astype("float32")
        error = abs(rms(a-s)-common)
        assert error<1e-7 and a.min()>0 and np.abs(a.sum(1,dtype=float)-1).max()<2e-7
        stats[arm].update(scale=scale,common=common,match_error=error,
                          between=rms(b[real]),between_share=(rms(b[real])/common)**2)
        if arm=="Real":
            assert stats[arm]["between"]<1e-7
        if arm in VIRTUAL or common<prev.P2-1e-10:
            cast[arm] = a
        if arm in ("R1","Signal") and scale<1:
            cast[arm+"Full"] = q.astype("float32")
    if seed==SEEDS[0]:
        cast["Replay"] = labels["Real"].astype("float32")
    return cast,stats


def run(ds,parts,plan):
    tic = perf_counter()
    dataset = DS.index(ds)
    d,raw,x,ev,query = data(ds)
    pd.testing.assert_frame_equal(partition(ds,d,ev),parts[parts.ds==ds].reset_index(drop=True))
    models = teachers(d,raw)
    features = ce.train.teacher_features(raw)[:,:32]
    old = pd.read_csv(M/f"{ds}_audit.csv").set_index(["h","seed"])
    out,rows = {},[]
    with np.load(M/f"{ds}.npz") as bank:
        for h in FOLDS:
            n = int(plan.loc[(ds,h),"steps"])
            keep,held = (d.fold!=h).to_numpy(),(ev.fold==h).to_numpy()
            t = d[keep].reset_index(drop=True)
            train,test = x[keep],query[held].cuda()
            assert set(t.person).isdisjoint(ev.person[held])
            pool = {v:models[h,v] for v in FOLDS if v!=h}
            fixed = groups(t,features[keep],dataset)
            for seed in SEEDS:
                sched = streams(train,h,seed,min(600,n),t.y.nunique())
                e = supervise(t,raw[keep],pool,h,seed,sched)
                q,stats = targets(t,fixed,sched[1][0].cpu().numpy(),e,
                                  dataset,h,seed,old.loc[(h,seed)])
                sched,ix = extend(sched,n,h,seed)
                if n>600:
                    k = e.shape[1]
                    q = {a:v.reshape(600,-1,k)[ix].reshape(-1,k) for a,v in q.items()}
                _,z,_,_ = solve(train,t,test,h,seed,n,q,presentations=sched,criterion=base.soft_ce)
                stem = f"fold{h}_{seed}_"
                if seed==SEEDS[0]:
                    np.testing.assert_array_equal(z.pop("Replay"),bank[stem+"P2"])
                out.update({stem+a:v for a,v in z.items()})
                rows.extend(dict(ds=ds,h=h,seed=seed,arm=a,**info) for a,info in stats.items())
                print(ds,h,seed,len(q),"elapsed",round(perf_counter()-tic,1),flush=True)
    assert len(rows)==24*(len(VIRTUAL)+2)
    np.savez_compressed(HERE/f"{ds}.npz",**out)
    pd.DataFrame(rows).to_csv(HERE/f"{ds}_training.csv",index=False)


if __name__=="__main__":
    parts = pd.read_csv(M/"folds.csv")
    plan = pd.read_csv(M/"steps.csv")
    pd.testing.assert_frame_equal(plan,choose(parts,pd.read_csv(M/"validation.csv.gz")))
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or DS:
            run(ds,parts,plan.set_index(["ds","h"]))
    torch.cuda.synchronize()
