"""Cross real person-action means with within-person log-odds contrasts. Training data only."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
G = HERE.parent
sys.path.insert(0,str(G))
from group_fit import (M, DS, FOLDS, SEEDS, base, data, teachers, ce, streams, extend, solve,
                       supervise, projected, teacher_parts, torch, partition, total, groups)
from allocation import project
from targets import SOFT


def cross(t, ids, e, owner, prev, w=None):
    if w is None:
        w = ce.weights(t.person.values,t.y.values,e.shape[1])[ids]
        w = (w/w.sum(1,keepdims=True)).ravel()
    fr = t.iloc[ids.ravel()].reset_index(drop=True)
    g = fr.groupby(["person","y"]).ngroup().to_numpy()
    size = np.bincount(g,w)
    factor = (w/size[g]*np.bincount(g)[g])[:,None]

    def mean(x):
        return total(x,g,w)/size[:,None]

    def rms(x):
        return np.sqrt(np.average((x*x).sum(1),weights=w))

    original = teacher_parts(e,fr)
    one = original[0]
    hard = (1-SOFT)*one
    p,_,ls,_ = projected(original,fr,w)
    f = projected(original,fr.assign(person=fr.fold),w)[0]
    s = projected(original,fr.assign(person=owner[ids.ravel()]),w)[0]
    if prev is not None:
        np.testing.assert_allclose([rms(x-ls) for x in (p,f,s)],prev,rtol=0,atol=1e-10)
    signal = teacher_parts((s-hard)/SOFT,fr)

    def restore(parts, reference):
        # Generalize P2's fixed LS budget to the reference's real person-action mean.
        _,rivals,odds = parts
        ref = (reference-hard)/SOFT
        budget = mean(ref*(1-one)).sum(1)
        lo = logit(budget)-odds.max()-1
        hi = logit(budget)-odds.min()+1
        for _ in range(48):
            mid = (hi+lo)/2
            below = np.bincount(g,w*expit(odds+mid[g])) < budget*size
            lo[below] = mid[below]
            hi[~below] = mid[~below]
        m = expit(odds+mid[g])[:,None]
        start = one*(1-m)+m*rivals
        return hard+SOFT*project(start*factor,ref*factor,fr)/factor

    bs,bf = (mean(x-ls)[g] for x in (s,f))
    alpha = rms(bs)/rms(bf)
    assert 0<alpha<1
    scaled = ls+alpha*(f-ls)
    n = projected(signal,fr,w)[0]
    q = dict(Neutral=n, Residual=restore(original,s), Restore=restore(signal,f),
             Shrink=restore(original,scaled))
    # Reduce only the larger of the two zero-mean targets to the common RMS.
    small = min(rms(p-ls),rms(n-ls))
    larger = p if rms(p-ls)>small else n
    q["Match"] = ls+(larger-ls)*(small/rms(larger-ls))
    info = dict(alpha=alpha,cosine=np.average((bs*bf).sum(1),weights=w)/(rms(bs)*rms(bf)),
                matched_P=int(larger is p),rms_P=rms(p-ls),rms_S=rms(s-ls))
    err = 0.
    for arm,ref in zip(q,(ls,s,f,scaled,ls)):
        z = q[arm]
        info["rms_"+arm] = rms(z-ls)
        q[arm] = z.astype("float32")
        err = max(err,abs(mean(q[arm]-ref)).max())
        assert q[arm].min()>0 and abs(q[arm].sum(1,dtype=float)-1).max()<2e-7
    assert err<1e-7 and abs(rms(q["Match"]-ls)-small)<1e-7
    assert abs(rms(mean(q["Shrink"]-ls)[g])-rms(bs))<1e-7
    info["err"] = err
    return q,info,p,s,f


def run(ds,original,bridge):
    tic = perf_counter()
    d,raw,x,ev,query = data(ds)
    if original and ds=="MOT":
        # Historical batches normalized contiguous XYZ. Reducing the strided six-axis view rounds differently.
        xyz = np.ascontiguousarray(raw[:,:,:3])
        x = torch.from_numpy(ce.worker_args(d.assign(**{"eval":False}),xyz,{})[0])
    if not original:
        parts = pd.read_csv(M/"folds.csv")
        pd.testing.assert_frame_equal(partition(ds,d,ev),parts[parts.ds==ds].reset_index(drop=True))
        plan = pd.read_csv(M/"steps.csv").set_index(["ds","h"])
        stats = pd.read_csv(G/f"{ds}_training.csv").pivot(index=["h","seed"],columns="arm",values="rms")
    if original and ds!="AICOS":
        sys.path.insert(0,str(M.parent/"selection"))
        from outer_fit import archived
        refs = archived(ds,FOLDS)
    else:
        refs = None
        models = teachers(d,raw)
    features = ce.train.teacher_features(raw)[:,:32]
    out,rows = {},[]
    source = M.parents[1] if original else M
    with np.load(source/f"{ds}.npz") as old, np.load(G/f"{ds}.npz") as group:
        for h in FOLDS:
            fixed = 600 if ds=="AICOS" else base.steps(ds,h)
            if bridge and fixed==plan.loc[(ds,h),"steps"]:
                continue  # Reuse the complete new cell when budgets coincide.
            n = fixed if original or bridge else int(plan.loc[(ds,h),"steps"])
            keep,held = (d.fold!=h).to_numpy(),(ev.fold==h).to_numpy()
            t = d[keep].reset_index(drop=True)
            train,test = x[keep],query[held].cuda()
            count = len(test)
            if original and ds=="AICOS":
                test = torch.cat((test,train.cuda()))  # Match the archived inference batch.
            assert set(t.person).isdisjoint(ev.person[held])
            if refs is None:
                pool = {v:models[h,v] for v in FOLDS if v!=h}
            owner = groups(t,features[keep],DS.index(ds))["Signal"]
            for seed in SEEDS:
                sched = streams(train,h,seed,min(600,n),t.y.nunique())
                if refs is None:
                    e = supervise(t,raw[keep],pool,h,seed,sched)
                else:
                    ids,e = refs.pop((ds,h,seed))
                    np.testing.assert_array_equal(sched[1][0].cpu().numpy().ravel(),ids)
                prev = None if original or bridge else stats.loc[(h,seed),["Real","Base","Signal"]].values
                q,info,p,s,f = cross(t,sched[1][0].cpu().numpy(),e,owner,prev)
                if original:
                    q["Signal"] = s.astype("float32")
                if bridge:
                    from targets import SMOOTH
                    ls = (1-SMOOTH)*np.eye(e.shape[1])[t.y.values[sched[1][0].cpu().numpy().ravel()]]+SMOOTH/e.shape[1]
                    q.update(LS10=ls.astype("float32"),P2=p.astype("float32"),
                             Fold=f.astype("float32"),Signal=s.astype("float32"))
                elif seed==SEEDS[0]:
                    q.update(CheckP=p.astype("float32"),Check2=(f if original else s).astype("float32"))
                sched,ix = extend(sched,n,h,seed)
                if n>600:
                    k = e.shape[1]
                    q = {a:v.reshape(600,-1,k)[ix].reshape(-1,k) for a,v in q.items()}
                _,z,_,_ = solve(train,t,test,h,seed,n,q,presentations=sched,criterion=base.soft_ce)
                stem = f"fold{h}_{seed}_"
                if seed==SEEDS[0] and not bridge:
                    np.testing.assert_array_equal(z.pop("CheckP")[:count],old[stem+"P2"])
                    if original:
                        ref = old[stem+"Fold"]
                    else:
                        ref = group[stem+"SignalFull" if stem+"SignalFull" in group else stem+"Signal"]
                    np.testing.assert_array_equal(z.pop("Check2")[:count],ref)
                out.update({stem+a:v[:count].copy() for a,v in z.items()})
                rows.append(dict(ds=ds,h=h,seed=seed,steps=n,**info))
                print(ds,h,seed,"elapsed",round(perf_counter()-tic,1),flush=True)
    if bridge:
        assert len(rows)==6*dict(KU=4,MOT=4,WISDM=3,AICOS=1)[ds] and len(out)==9*len(rows)
    else:
        assert len(rows)==24 and len(out)==(144 if original else 120)
    name = ("old_" if original else "bridge_" if bridge else "")+ds
    np.savez_compressed(HERE/f"{name}.npz",**out)
    pd.DataFrame(rows).to_csv(HERE/f"{name}_training.csv",index=False)


if __name__=="__main__":
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        assert not {"--old","--bridge"}.issubset(sys.argv)
        for ds in [x for x in sys.argv[1:] if not x.startswith("--")] or DS:
            run(ds,"--old" in sys.argv,"--bridge" in sys.argv)
    torch.cuda.synchronize()
