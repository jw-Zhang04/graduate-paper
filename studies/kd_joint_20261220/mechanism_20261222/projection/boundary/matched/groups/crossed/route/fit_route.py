"""Early-window gradient routing. Inner models never see the two held-out folds."""
from itertools import combinations
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0,str(X))
import train_cross as tc
from train_cross import torch, base, ce, M, SEEDS, DS, FOLDS, total
from inner_fit import forest, SEEDS_IN

PATHS = X.parents[3]/"relations"
sys.path[:0] = [str(PATHS/"paths"),str(PATHS)]
from fit_paths import probe

READ = (600,750,900,1050,1200)


def targets(t, sched, e, owner, order, inner):
    ids = sched[1][0][:600].cpu().numpy()
    fr = t.iloc[ids.ravel()].reset_index(drop=True)
    w = ce.weights(t.person.values,t.y.values,e.shape[1])[ids]
    w = (w/w.sum(1,keepdims=True)).ravel()
    parts = tc.teacher_parts(e,fr)
    s,_,ls,_ = tc.projected(parts,fr.assign(person=owner[ids.ravel()]),w)
    g = fr.groupby(["person","y"]).ngroup().to_numpy()
    mass = np.bincount(g,w)[:,None]
    mean = total(s,g,w)/mass
    m = mean[g]
    z = {a:v.astype("float32") for a,v in dict(M=m,S=s,D=(m+s)/2,L=ls).items()}
    err = max(abs(total(z[a],g,w)/mass-mean).max() for a in "MSD")
    assert err<1e-7 and min(q.min() for q in z.values())>0
    assert max(abs(q.sum(1,dtype=float)-1).max() for q in z.values())<2e-7
    # Both modules see the same forward pass. Only their target in the backward pass differs.
    routes = dict(E="SMM",H="MSM",B="MMM",F="SSM")
    routes.update(dict(L="LLL") if inner else dict(D="DDM",Es="SMS",Hs="MSS"))
    later = (96*order[600:,None]+np.arange(96)).ravel()
    assert np.array_equal(np.sort(later),np.arange(len(fr)))
    def block(j):
        return {name:np.concatenate([z[spec[j]],z[spec[2]][later]]) for name,spec in routes.items()}
    return block(0),block(1),err


def features(net,x):
    rows = []
    hook = net.head.register_forward_pre_hook(lambda m,args:rows.append(args[0].detach().cpu().numpy()))
    try:
        base.predict(net,x)
    finally:
        hook.remove()
    return np.concatenate(rows).astype(float)


def run(ds,inner):
    tic = perf_counter()
    d,raw,x,ev,test = tc.data(ds)
    parts = pd.read_csv(M/"folds.csv")
    pd.testing.assert_frame_equal(tc.partition(ds,d,ev),parts[parts.ds==ds].reset_index(drop=True))
    feats = ce.train.teacher_features(raw)
    if inner:
        trees = {a:forest(d[d.fold==a],feats[d.fold==a]) for a in FOLDS}
        splits = list(combinations(FOLDS,2))
    else:
        trees = tc.teachers(d,raw)
        splits = [(h,) for h in FOLDS]
        previous = np.load(X/"timing"/f"{ds}.npz")
    outputs,checks = {},[]
    for split in splits:
        if inner:
            a,b = split
            key = 20+10*a+b
            keep = d.fold.isin(split).to_numpy()
            held = ~ev.fold.isin(split).to_numpy()
            pool = {a:trees[b],b:trees[a]}
        else:
            key, = split
            keep,held = (d.fold!=key).to_numpy(),(ev.fold==key).to_numpy()
            pool = {v:trees[key,v] for v in FOLDS if v!=key}
        t = d[keep].reset_index(drop=True)
        assert set(t.person).isdisjoint(ev.person[held]) and set(t.fold)==set(pool)
        owner = tc.groups(t,feats[keep,:32],DS.index(ds))["Signal"]
        train,query = x[keep],test[held].cuda()
        k = t.y.nunique()
        if not inner:
            clean = train.cuda()
        for seed in (SEEDS_IN if inner else SEEDS):
            sched = tc.streams(train,key,seed,600,k)
            e = tc.supervise(t,raw[keep],pool,key,seed,sched)
            sched,order = tc.extend(sched,1200,key,seed)
            body,head,err = targets(t,sched,e,owner,order,inner)
            prefix = f"fold{key}_{seed}_"
            def observe(step,arm,net):
                z = base.predict(net,query)
                pred = z.argmax(1).astype("uint8")
                name = prefix+arm+"_"+str(step)
                log = dict(ds=ds,key=key,seed=seed,arm=arm,step=step,err=err)
                if not inner:
                    if arm in ("B","F"):
                        ref = prefix+{"B":"MM","F":"SM"}[arm]+"_"+str(step)
                        if step==600:
                            ref = prefix+{"B":"MM","F":"SS"}[arm]+"_600"
                        np.testing.assert_array_equal(pred,previous[ref])
                        yy = ev.y.values[held]
                        nll = np.logaddexp.reduce(z.astype(float),axis=1)-z[np.arange(len(z)),yy]
                        np.testing.assert_array_equal(nll.astype("float32"),previous[ref+"_nll"])
                    if step==600 and arm.endswith("s"):
                        np.testing.assert_array_equal(pred,outputs[prefix+arm[0]+"_600"])
                    if step in (600,1200):
                        clean_z = base.predict(net,clean)
                        w = ce.weights(t.person.values,t.y.values,k)
                        for tag,scores,truth,weights in [("train",clean_z,t.y.values,w),
                                ("test",z,ev.y.values[held],1/ev.person[held].groupby(ev.person[held]).transform("size").values)]:
                            lp = np.logaddexp.reduce(scores.astype(float),axis=1)-scores[np.arange(len(scores)),truth]
                            log[tag+"_nll"] = np.average(lp,weights=weights)
                    if step==1200 and arm in "BEHF":
                        fitted,log["probe_err"] = probe(features(net,clean),features(net,query),t,k)
                        outputs[prefix+"probe"+arm+"_1200"] = fitted.argmax(1).astype("uint8")
                outputs[name] = pred
                checks.append(log)
            observers = {n:lambda arm,net,n=n:observe(n,arm,net) for n in READ}
            _,last,_,_ = tc.solve(train,t,query,key,seed,1200,body,head_Q=head,presentations=sched,
                                  criterion=base.soft_ce,observers=observers)
            for arm,z in last.items():
                np.testing.assert_array_equal(z.argmax(1),outputs[prefix+arm+"_1200"])
            print(ds,key,seed,len(checks),round(perf_counter()-tic,1),flush=True)
    if not inner:
        previous.close()
    assert len(checks)==(60 if inner else 168)*len(READ)
    name = ("inner_" if inner else "")+ds
    np.savez_compressed(HERE/(name+".npz"),**outputs)
    pd.DataFrame(checks).to_csv(HERE/(name+"_checks.csv"),index=False)


if __name__=="__main__":
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    inner = sys.argv[1]=="inner"
    assert inner or sys.argv[1]=="outer"
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[2:] or DS:
            run(ds,inner)
    torch.cuda.synchronize()
