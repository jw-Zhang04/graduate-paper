"""Two fixed-target controls. Keep each true probability and equalize only group wrong means."""
from pathlib import Path
from time import perf_counter
import sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0,str(X))
import train_cross as tc
from train_cross import torch, base, ce, M, SEEDS, DS, FOLDS, total, project
from budget import choose

ARMS = {"RD":"Residual","SD":"Shrink"}


def controls(t, ids, originals, w=None):
    k = originals["Residual"].shape[1]
    fr = t.iloc[ids.ravel()].reset_index(drop=True)
    if w is None:
        w = ce.weights(t.person.values,t.y.values,k)[ids]
        w = (w/w.sum(1,keepdims=True)).ravel()
    g = fr.groupby(["person","y"]).ngroup().to_numpy()
    mass = np.bincount(g,w)
    factor = (w*np.bincount(g)[g]/mass[g])[:,None]
    one = np.eye(k)[fr.y.values]
    true = one.astype(bool)
    ls = .9*one+.1/k
    def mean(a):
        return total(a,g,w)/mass[:,None]
    def rms(a):
        return np.sqrt(np.average((a*a).sum(1),weights=w))
    out,log = {},[]
    for key,src in ARMS.items():
        q = originals[src].astype(float)
        # Uniform columns are the target of matrix scaling, NOT the window labels.
        equal = q*one+(1-one)*((q*(1-one)).sum(1)/(k-1))[:,None]
        v = (project(q*factor,equal*factor,fr)/factor).astype("float32")
        np.testing.assert_array_equal(v[true],q[true])
        err = abs(mean(v-equal)).max()
        assert err<1e-7 and v.min()>0 and abs(v.sum(1,dtype=float)-1).max()<2e-7
        # project checks separability of log scaling before casting. Verify after storage too.
        delta = np.log(v/q)*(1-one)
        centered = (delta-delta.sum(1,keepdims=True)/(k-1))*(1-one)
        odds = abs(centered-mean(centered)[g]).max()
        assert odds<1e-6
        full = rms(mean(q-ls)[g])
        diff = rms(mean(equal-ls)[g])
        rival = rms(mean(q-equal)[g])
        assert abs(full**2-diff**2-rival**2)<1e-10
        out[key] = v
        log.append(dict(arm=key,mean_err=err,log_err=odds,full=full,difficulty=diff,
                        rival=rival,window_change=rms(v-q)))
    assert abs(log[0]["full"]-log[1]["full"])<1e-7
    return out,log


def run(ds,mode):
    old = mode=="old"
    tic = perf_counter()
    plan = pd.read_csv(M/"steps.csv")
    parts = pd.read_csv(M/"folds.csv")
    pd.testing.assert_frame_equal(plan,choose(parts,pd.read_csv(M/"validation.csv.gz")))
    plan = plan.set_index(["ds","h"])
    d,raw,x,ev,query = tc.data(ds)
    if not old:
        pd.testing.assert_frame_equal(tc.partition(ds,d,ev),parts[parts.ds==ds].reset_index(drop=True))
    elif ds=="MOT":
        x = torch.from_numpy(ce.worker_args(d.assign(**{"eval":False}),np.ascontiguousarray(raw[:,:,:3]),{})[0])
    if old and ds!="AICOS":
        sys.path.insert(0,str(M.parent/"selection"))
        from outer_fit import archived
        refs = archived(ds,FOLDS)
    else:
        refs = None
        trees = tc.teachers(d,raw)
    feats = ce.train.teacher_features(raw)[:,:32]
    name = ("" if mode=="new" else mode+"_")+ds
    stats = pd.read_csv(X/f"{name}_training.csv").set_index(["h","seed"])
    rows,out,short,early = [],{},{},[]
    with np.load(X/f"{name}.npz") as archive:
        for h in FOLDS:
            n = int(plan.loc[(ds,h),"steps"]) if mode=="new" else (600 if ds=="AICOS" else base.steps(ds,h))
            if mode=="bridge" and n==plan.loc[(ds,h),"steps"]:
                continue
            keep,held = (d.fold!=h).to_numpy(),(ev.fold==h).to_numpy()
            t = d[keep].reset_index(drop=True)
            assert set(t.person).isdisjoint(ev.person[held])
            train,test = x[keep],query[held].cuda()
            size = len(test)
            if old and ds=="AICOS":
                test = torch.cat((test,train.cuda()))
            k = t.y.nunique()
            owner = tc.groups(t,feats[keep],DS.index(ds))["Signal"]
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                sched = tc.streams(train,h,seed,min(n,600),k)
                ids = sched[1][0].cpu().numpy()
                if refs is None:
                    pool = {v:trees[h,v] for v in FOLDS if v!=h}
                    e = tc.supervise(t,raw[keep],pool,h,seed,sched)
                else:
                    windows,e = refs.pop((ds,h,seed))
                    np.testing.assert_array_equal(ids.ravel(),windows)
                orig,info,*_ = tc.cross(t,ids,e,owner,None)
                last = stats.loc[h,seed]
                assert last.steps==n and all(abs(info[a]-last[a])<1e-10 for a in ("alpha","rms_Residual","rms_Shrink"))
                q,log = controls(t,ids,orig)
                replay = seed==SEEDS[0]
                if replay:
                    q.update({a:orig[a] for a in ARMS.values()})
                sched,ix = tc.extend(sched,n,h,seed)
                if n>600:
                    q = {a:v.reshape(600,-1,k)[ix].reshape(-1,k) for a,v in q.items()}
                def read600(a,net):
                    z0 = base.predict(net,test)
                    if a in ARMS:
                        short[stem+a] = z0
                    else:
                        with np.load(X/f"bridge_{ds}.npz") as prior:
                            np.testing.assert_array_equal(z0,prior[stem+a])
                obs = {600:read600} if n>600 else None
                _,z,_,_ = tc.solve(train,t,test,h,seed,n,q,presentations=sched,criterion=base.soft_ce,observers=obs)
                if obs:
                    early.extend(dict(ds=ds,mode="bridge",h=h,seed=seed,n=600,replay=replay,**v) for v in log)
                if replay:
                    for a in ARMS.values():
                        np.testing.assert_array_equal(z.pop(a)[:size],archive[stem+a])
                out.update({stem+a:v[:size].copy() for a,v in z.items()})
                rows.extend(dict(ds=ds,mode=mode,h=h,seed=seed,n=n,replay=replay,**v) for v in log)
            print(name,h,len(out),round(perf_counter()-tic,1),flush=True)
    assert len(rows)==len(out)==2*len(stats)
    np.savez_compressed(HERE/f"{name}.npz",**out)
    pd.DataFrame(rows).to_csv(HERE/f"{name}_check.csv",index=False)
    if early:
        assert len(early)==len(short)==2*len(pd.read_csv(X/f"bridge_{ds}_training.csv"))
        np.savez_compressed(HERE/f"bridge_{ds}.npz",**short)
        pd.DataFrame(early).to_csv(HERE/f"bridge_{ds}_check.csv",index=False)


if __name__=="__main__":
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for mode in sys.argv[1].split(","):
            for ds in sys.argv[2:] or DS:
                if mode=="bridge" and ds in ("KU","WISDM"):
                    continue
                run(ds,mode)
    torch.cuda.synchronize()
