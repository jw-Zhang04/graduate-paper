"""Paired mean permutations and logit-only baselines. See protocol.md before running."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0, str(X))
import train_cross as tc
from train_cross import DS, SEEDS, FOLDS, M, torch, base, ce, total, project
from budget import choose
from torch.nn import functional as F


def rotations(ds, k):
    # Each class visits each other wrong slot once. Never rotate the true class.
    maps = np.tile(np.arange(k), (k-2, k, 1))
    for y in range(k):
        rng = np.random.default_rng([20261224, 34, DS.index(ds), y])
        order = rng.permutation(np.delete(np.arange(k), y))
        for j, mapping in enumerate(maps):
            mapping[y, order] = np.roll(order, j+1)
        np.testing.assert_array_equal(np.sort(np.vstack([np.arange(k), maps[:, y]])[:, order], axis=0),
                                      np.broadcast_to(np.sort(order)[:, None], (k-1,k-1)))
    return maps


def rotate_means(ds, labels, fr, w):
    """Balance wrong columns without permuting the row-specific odds."""
    k = labels["Residual"].shape[1]
    y = fr.y.to_numpy()
    g = fr.groupby(["person", "y"]).ngroup().to_numpy()
    v = fr.groupby(["fold", "y"]).ngroup().to_numpy()
    factor = (w / np.bincount(g, w)[g] * np.bincount(g)[g])[:, None]
    truth = np.arange(len(y)), y
    ls = .9*np.eye(k)[y]+.1/k

    def mean(q, group):
        return total(q, group, w)/np.bincount(group, w)[:,None]

    def rms(q):
        return np.sqrt(np.average((q*q).sum(1),weights=w))

    targets, stats = {}, []
    maps = rotations(ds, k)
    for arm in ("Residual", "Shrink"):
        ref = labels[arm].astype(float)
        initial = mean(ref, g)
        for j, cols in enumerate(maps, 1):
            moved = np.take_along_axis(ref,cols[y],axis=1)
            changed = project(ref*factor, moved*factor, fr)/factor
            stored = changed.astype("float32")
            np.testing.assert_array_equal(stored[truth],ref[truth])
            assert stored.min() > 0 and abs(stored.sum(1,dtype=float)-1).max()<2e-7
            target = mean(moved, g)
            np.testing.assert_allclose(np.sort(target, axis=1),np.sort(initial,axis=1),rtol=0,atol=1e-12)
            err = abs(mean(stored, g)-target).max()
            fold = abs(mean(stored-ls, v)).max()
            assert max(err, fold) < 1e-7
            name = arm+str(j)
            targets[name] = stored
            stats.append(dict(arm=arm,shift=j,mean_err=err,fold_err=fold,
                              mean_change=rms((target-initial)[g]),label_change=rms(changed-ref),
                              rms_before=rms(ref-ls),rms_after=rms(changed-ls)))
    return targets,stats


def objective(name, beta):
    def criterion(tag, z, i, y, w, q):
        weight = w[i]/w[i].sum()
        target = q[tag][i]
        hard = (weight * F.cross_entropy(z, y[i], reduction="none")).sum()
        if name=="DIST":
            # Restore the pre-temperature forest probabilities, including its floor.
            p = z.softmax(1)
            t = target.square()
            t = t/t.sum(1,keepdim=True)

            def relation(a,b):
                a = a-a.mean(1,keepdim=True)
                b = b-b.mean(1,keepdim=True)
                return 1-((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)+1e-8)).mean()
            return hard+2*(relation(p,t)+relation(p.T,t.T)), None
        lam = int(name[-2:])/100
        kd = -(target*F.log_softmax(z/2,dim=1)).sum(1)
        if name.startswith("DKD"):
            mask = y[i,None] == torch.arange(z.size(1),device=z.device)
            other = target.masked_fill(mask,0.)
            r = other.sum(1)
            cond = -(other*F.log_softmax((z/2).masked_fill(mask,-1000.),dim=1)).sum(1)/r
            kd = kd+(beta-r)*cond
        return (1-lam)*hard + 4*lam*(weight*kd).sum(), None
    return criterion


def check_losses(k):
    # Check gradients against the two explicit KLs and a correlation matrix.
    gen = torch.Generator().manual_seed(34)
    z = torch.randn(96,k,dtype=torch.float64,generator=gen,requires_grad=True)
    t = torch.randn(96,k,dtype=z.dtype,generator=gen).softmax(1)
    i = torch.arange(len(z))
    w = torch.rand(len(z),dtype=z.dtype,generator=gen)
    y = i%k
    mask = y[:,None] == torch.arange(k)
    avg = lambda a: (w*a).sum()/w.sum()
    grad = lambda a: torch.autograd.grad(a,z,retain_graph=True)[0]
    hard = avg(F.cross_entropy(z,y,reduction="none"))
    p = (z/2).softmax(1)
    def explicit(a):
        b = a[~mask].reshape(-1,k-1)
        return torch.stack((a[mask],b.sum(1)),dim=1), b/b.sum(1,keepdim=True)
    def kl(a,b):
        return F.kl_div(a.log(),b,reduction="none").sum(1)
    ps,po = explicit(p)
    ts,to = explicit(t)
    beta = float(avg(ts[:,1]))
    def corr(a,b):
        c = torch.corrcoef(torch.cat([a,b]))[:len(a),len(a):].diagonal()
        return 1-c.mean()
    u = z.softmax(1)
    v = (2*t.log()).softmax(1)
    for name in BASE[2:]:
        if name=="DIST":
            ref = hard+2*(corr(u,v)+corr(u.T,v.T))
        else:
            lam = int(name[-2:])/100
            term = kl(ps,ts)+beta*kl(po,to) if name.startswith("DKD") else kl(p,t)
            ref = (1-lam)*hard+lam*4*avg(term)
        obj = objective(name,beta)("x",z,i,y,w,{"x":t})[0]
        err = float((grad(obj)-grad(ref)).abs().max())
        assert err < (2e-5 if name=="DIST" else 1e-12), (k,name,err)


BASE = ("CE","LS05","KD25","KD50","DKD25","DKD50","DIST")

def run(ds, parts, plan):
    start = perf_counter()
    d,raw,x,ev,test = tc.data(ds)
    pd.testing.assert_frame_equal(tc.partition(ds,d,ev),parts[parts.ds==ds].reset_index(drop=True))
    models = tc.teachers(d,raw)
    features = ce.train.teacher_features(raw)[:,:32]
    known = pd.read_csv(X/f"{ds}_training.csv").set_index(["h","seed"])
    records, scores = [], {}
    k = d.y.nunique()
    with np.load(X/f"{ds}.npz") as archive:
        for h in FOLDS:
            keep, held = (d.fold!=h).to_numpy(), (ev.fold==h).to_numpy()
            train, query = x[keep], test[held].cuda()
            t = d[keep].reset_index(drop=True)
            assert set(t.person).isdisjoint(ev.person[held])
            n = int(plan.loc[(ds,h),"steps"])
            pool = {v:models[h,v] for v in FOLDS if v!=h}
            owner = tc.groups(t,features[keep],DS.index(ds))["Signal"]
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                sched = tc.streams(train,h,seed,min(600,n),k)
                ids = sched[1][0].cpu().numpy()
                e = tc.supervise(t,raw[keep],pool,h,seed,sched)
                original,info,*_ = tc.cross(t,ids,e,owner,None)
                last = known.loc[h,seed]
                for key in ("rms_Residual","rms_Shrink","alpha"):
                    assert abs(info[key]-last[key]) < 1e-10 and last.steps==n
                fr = t.iloc[ids.ravel()].reset_index(drop=True)
                w = ce.weights(t.person.values,t.y.values,k)[ids]
                w = (w/w.sum(1,keepdims=True)).ravel()
                targets,stats = rotate_means(ds,original,fr,w)
                one = np.eye(k)[fr.y.values]
                beta = float(np.float32(np.average((e*(1-one)).sum(1),weights=w)))
                targets["LS05"] = (.95*one+.05/k).astype("float32")
                if seed==SEEDS[0]:
                    for arm in ("Residual","Shrink"):
                        targets[arm] = original[arm]
                sched,ix = tc.extend(sched,n,h,seed)
                def ordered(arr):
                    return arr.reshape(len(ids),-1,k)[ix].reshape(-1,k) if n>600 else arr
                def fit(labels,criterion=None,verify=False):
                    opts = {} if criterion is None else dict(criterion=criterion)
                    _,z,_,audit = tc.solve(train,t,query,h,seed,n,labels,presentations=sched,
                                          verify=verify,**opts)
                    if verify:
                        assert audit["matches_eager"]
                    return z
                z = fit({a:ordered(v) for a,v in targets.items()},base.soft_ce)
                if seed==SEEDS[0]:
                    for arm in ("Residual","Shrink"):
                        np.testing.assert_array_equal(z.pop(arm),archive[stem+arm])
                z.update(fit({"CE":None}))
                te = ordered(e)
                for name in BASE[2:]:
                    z.update(fit({name:te},objective(name,beta),verify=h==0 and seed==SEEDS[0]))
                scores.update({stem+a:v for a,v in z.items()})
                records.extend(dict(ds=ds,h=h,seed=seed,steps=n,beta=beta,replay=seed==SEEDS[0],**row)
                               for row in stats)
                print(ds,h,seed,len(z),n,round(perf_counter()-start,1),flush=True)
    assert len(records)==24*2*(k-2) and len(scores)==len(records)+24*len(BASE)
    np.savez_compressed(HERE/f"{ds}.npz",**scores)
    pd.DataFrame(records).to_csv(HERE/f"{ds}_training.csv",index=False)


if __name__=="__main__":
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    for k in (5,6):
        check_losses(k)
    parts = pd.read_csv(M/"folds.csv")
    plan = pd.read_csv(M/"steps.csv")
    pd.testing.assert_frame_equal(plan,choose(parts,pd.read_csv(M/"validation.csv.gz")))
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or DS:
            run(ds,parts,plan.set_index(["ds","h"]))
    torch.cuda.synchronize()
