"""Complete the paired common-budget comparison, reusing the original GPU training path."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]/"mechanism_20261222/projection"
M = PROJ/"boundary/matched"
X = M/"groups/crossed"
R = X/"rivals"
sys.path.insert(0, str(R))
import fit_rivals as old
from fit_rivals import tc, DS, FOLDS, SEEDS, torch, ce, base
from inner_fit import STEPS, SEEDS_IN, forest
from targets import projected, teacher_parts


def load(ds):
    d, raw, x, ev, query = tc.data(ds)
    parts = pd.read_csv(M/"folds.csv")
    pd.testing.assert_frame_equal(tc.partition(ds,d,ev),parts[parts.ds==ds].reset_index(drop=True))
    return d,raw,x,ev,query


def rows(t, ids, e):
    frame = t.iloc[ids.ravel()].reset_index(drop=True)
    k = e.shape[1]
    w = ce.weights(t.person.values,t.y.values,k)[ids].astype(float)
    w = (w/w.sum(1,keepdims=True)).ravel()
    one = np.eye(k)[frame.y.to_numpy()]
    beta = float(np.average((e*(1-one)).sum(1),weights=w))
    return frame,w,one,beta


def controls(e,one,w,beta):
    target = .1*(1-1/e.shape[1])
    lam = target/beta
    assert 0 < lam < 1
    qs = {a:((1-v)*one+v*e.astype(float)).astype("float32") for a,v in (("Raw50",.5),("Mass",lam))}
    err = abs(np.average((qs["Mass"]*(1-one)).sum(1),weights=w)-target)
    assert err < 1e-7
    return qs,lam,err


def order(values, ix, m):
    if len(ix)==m:
        return values
    k = values.shape[1]
    return values.reshape(m,-1,k)[ix].reshape(-1,k)


def run(ds, folder):
    start = perf_counter()
    d,raw,x,ev,query = load(ds)
    k = d.y.nunique()
    models = tc.teachers(d,raw)
    plan = pd.read_csv(M/"steps.csv").set_index(["ds","h"])
    beta_old = pd.read_csv(R/f"{ds}_training.csv")[["h","seed","beta"]].drop_duplicates().set_index(["h","seed"])
    scores, log = {}, []
    with np.load(M/f"{ds}.npz") as p2, np.load(R/f"{ds}.npz") as kd:
        for h in FOLDS:
            keep,held = (d.fold!=h).to_numpy(),(ev.fold==h).to_numpy()
            t = d[keep].reset_index(drop=True)
            assert set(t.person).isdisjoint(ev.person[held])
            train,test = x[keep],query[held].cuda()
            pool = {v:models[h,v] for v in FOLDS if v!=h}
            n = int(plan.loc[(ds,h),"steps"])
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                sched = tc.streams(train,h,seed,min(n,600),k)
                ids = sched[1][0].cpu().numpy()
                e = tc.supervise(t,raw[keep],pool,h,seed,sched)
                fr,w,one,beta = rows(t,ids,e)
                assert abs(beta-beta_old.loc[h,seed].beta)<1e-7
                q,lam,err = controls(e,one,w,beta)
                replay = seed==SEEDS[0]
                if replay:
                    q["P2"] = projected(teacher_parts(e,fr),fr,w)[0].astype("float32")
                sched,ix = tc.extend(sched,n,h,seed)
                zq = {tag:order(a,ix,len(ids)) for tag,a in q.items()}
                _,z,_,check = tc.solve(train,t,test,h,seed,n,zq,presentations=sched,
                                        criterion=base.soft_ce,verify=replay and h==0)
                if replay:
                    np.testing.assert_array_equal(z.pop("P2"),p2[stem+"P2"])
                    _,kz,_,_ = tc.solve(train,t,test,h,seed,n,{"KD25":order(e,ix,len(ids))},
                                         presentations=sched,criterion=old.objective("KD25",beta))
                    np.testing.assert_array_equal(kz["KD25"],kd[stem+"KD25"])
                scores.update({stem+a:v for a,v in z.items()})
                log.append(dict(ds=ds,h=h,seed=seed,n=n,n_train=t.person.nunique(),
                                n_eval=ev[held].person.nunique(),beta=beta,lam=lam,
                                raw_wrong=.5*beta,target=.1*(1-1/k),error=err,replayed=replay,
                                eager=check.get("matches_eager",False)))
                print("common",ds,h,seed,n,round(lam,5),round(perf_counter()-start,1),flush=True)
    assert len(scores)==48
    pd.DataFrame(log).to_csv(folder/f"{ds}.csv",index=False)
    np.savez_compressed(folder/f"{ds}.npz",**scores)


if __name__=="__main__":
    base.setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    folder = HERE/"common"
    folder.mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or DS:
            run(ds,folder)
    torch.cuda.synchronize()
