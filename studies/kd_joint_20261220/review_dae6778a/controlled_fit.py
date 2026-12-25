"""Reconstruct legal exchanges and run just one matched-amplitude check on WM."""
from pathlib import Path
import sys
from time import perf_counter
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
U = HERE.parent / "mixture_20261225/transfer"
sys.path.insert(0, str(U / "components"))
from components_fit import (CACHE, RUN, SEEDS, SOURCES, inputs, teachers, draws,
                            present, donors, targets, ce, fit, base, torch, pd, np)

SAVE = RUN / "review_dae6778a"
ARMS = ("P3", "P6", "swap")


def matched(f, obj):
    g = f.groupby(["ds","person","action",np.arange(len(f))//19200]).ngroup().values
    n = np.bincount(g)
    assert len(n) == 54*5*6 and (n>1).all()
    truth = np.eye(5)[f.action]
    ls = .9*truth + .02
    q = np.stack([obj[key][0] for key in ARMS]).astype(float)
    w = obj["LS10"][1]
    assert all(np.array_equal(w, obj[key][1]) for key in ARMS) and (w==1/64).all()
    np.testing.assert_allclose(ls, obj["LS10"][0], atol=3e-8)

    def parts(z):
        true = (z*truth).sum(2,keepdims=True)
        equal = true*truth + (1-true)*(1-truth)/4
        return equal-ls, z-equal

    def energy(z):
        return np.stack([np.bincount(g, a)/n for a in np.square(z).sum(2)])

    H,V = parts(q)
    h,v = map(lambda x: np.sqrt(energy(x)), (H,V))
    alpha = np.divide(h.min(0), h, out=np.zeros_like(h), where=h>1e-14)
    beta = np.divide((alpha*v).min(0), v, out=np.zeros_like(v), where=v>1e-14)
    assert (alpha<=1).all() and (beta>=0).all() and (beta<=alpha+1e-12).all()
    new = (ls + alpha[:,g,None]*H + beta[:,g,None]*V).astype("float32")
    assert new.min()>0 and abs(new.sum(2,dtype=float)-1).max()<2e-7
    mean_err = max(abs(np.bincount(g, x)/n).max() for a in new-ls for x in a.T)
    h2,v2 = parts(new.astype(float))
    eh,ev = energy(h2),energy(v2)
    err = max(np.ptp(np.sqrt(t),axis=0).max() for t in (eh,ev))
    assert err<1e-7 and mean_err<1e-7
    info = []
    for i,key in enumerate(ARMS):
        for domain in ["MOT","WISDM"]:
            mask = (f.ds==domain).values
            idx = np.unique(g[mask])
            def avg(x):
                return np.average(x[i,idx],weights=n[idx])
            info.append(dict(arm=key, ds=domain, groups=len(idx), count=mask.sum(),
                H=avg(h*h), V=avg(v*v), H2=avg(eh), V2=avg(ev),
                alpha=avg(alpha), beta=avg(beta), mean_err=mean_err, rms_err=err,
                zero_H=int((eh[i,idx]<1e-14).sum()), zero_V=int((ev[i,idx]<1e-14).sum())))
    return {key:(new[i],w) for i,key in enumerate(ARMS)}, pd.DataFrame(info)


def support(f,stream,models,logged):
    # Re-score untouched inputs. The post-projection labels no longer contain the offsets.
    x = np.concatenate([ce.train.teacher_features(b) for b in np.array_split(stream[-1],32)])
    people = f.groupby(["ds","person"],sort=True).h.first().reset_index()
    e = np.full((len(f),5),np.nan)
    for (ds,v),ix in f.groupby(["ds","h"]).indices.items():
        e[ix] = ce.train.soften(models[ds,v,6].predict_proba(x[ix]).astype("float32"))
    who = f.groupby(["ds","person"]).ngroup().values
    group = who*5+f.action.values
    sums = np.zeros((54*5,5))
    np.add.at(sums,group,e)
    m = (sums/np.bincount(group)[:,None]).reshape(54,5,5)
    m[:,np.arange(5),np.arange(5)] = 0
    avg = np.zeros_like(m)
    allowed = np.zeros((54,54),bool)
    possible = np.zeros(54,bool)
    max_move = np.zeros(54,bool)
    for ix in people.groupby(["ds","h"]).indices.values():
        a = m[ix]
        avg[ix] = a.sum(2,keepdims=True)*a.sum(0)/a.sum((0,2))[:,None]
        shifts = a-avg[ix]
        ok = ((avg[ix,None]+shifts[None]>0)|np.eye(5,dtype=bool)).all((2,3))
        assert ok.diagonal().all()
        allowed[np.ix_(ix,ix)] = ok
        # With self loops, an off-diagonal edge can participate iff it is on a cycle.
        _,cc = connected_components(ok, directed=True, connection="strong")
        possible[ix] = np.bincount(cc)[cc]>1
        row,col = linear_sum_assignment(np.where(ok, np.eye(len(ix)), np.inf))
        max_move[ix[row]] = row!=col
    delta = m-avg
    power = np.square(delta).sum((1,2))
    mass = .25*power[who].mean()/5
    np.testing.assert_allclose(mass,logged.mass,atol=1e-9,rtol=1e-5)
    idx = np.arange(54)
    maps = np.array([np.fromstring(row.donor,sep=" ",dtype=int) for row in logged.itertuples()])
    assert maps.shape==(3,54) and (np.sort(maps)==idx).all() and allowed[idx,maps].all()
    dist = np.square(delta[maps]-delta).sum((2,3))
    np.testing.assert_allclose(dist.sum(1)/(2*power.sum()),logged.distance,atol=1e-9)
    assert (maps[:,~possible]==idx[~possible]).all()
    assert np.array_equal((maps!=idx).sum(1),logged.moved)
    return people.assign(moves=(maps!=idx).sum(0),eligible=possible.astype(int),
                         max_assignment=max_move.astype(int),power=power,displacement=dist.mean(0))


def run(folds):
    t,raw,_,_ = inputs(CACHE)
    ref = pd.read_csv(U/"components/audit.csv").set_index(["h","seed"])
    log = pd.read_csv(U/"replication/exchange.csv").query("arm!='E'")
    SAVE.mkdir(exist_ok=True)
    start = perf_counter()
    for h in folds:
        tag = "".join(str(i) for i in range(4) if i!=h)
        key = 3000+int(tag)
        use = (t.ds.isin(SOURCES["WM"]) & (t.h!=h)).values
        tr = t[use].reset_index(drop=True)
        wave = raw[use]
        models = teachers(tr,ce.train.teacher_features(wave))
        for seed in SEEDS:
            path = SAVE / f"WM_{tag}_{seed}.pt"
            if path.exists():
                continue
            ids,audit = draws(tr,pd.DataFrame(.1,index=SOURCES["WM"],columns=range(5)),key,seed,30,per_epoch=3840)
            assert audit["quota_err"]==0
            stream = present(wave,30,key,seed,True,ids)
            f = tr.iloc[ids].reset_index(drop=True)
            meta = support(f,stream,models,log[(log.outer==h)&(log.seed==seed)])
            obj,_ = targets(tr,stream,models,donors(tr,ids,key,seed))
            for a in ARMS:
                en = np.square(obj[a][0]-obj["LS10"][0]).sum(1).mean()
                np.testing.assert_allclose(en,ref.loc[(h,seed),a],atol=1e-9,rtol=1e-6)
            arms,info = matched(f,obj)
            replay = seed==SEEDS[0]
            if replay:
                arms["old"] = obj["P6"]
            states = {}
            fit(stream,stream[3][:64].cuda(),arms,verify=replay,states=states)
            if replay:
                old = torch.load(RUN/path.name,weights_only=True)[1800]["P6"]
                for k,v in states.pop("old").items():
                    torch.testing.assert_close(v,old[k],atol=0,rtol=0)
            info.assign(outer=h,seed=seed).to_csv(path.with_suffix(".energy.csv"),index=False)
            meta.assign(outer=h,seed=seed).to_csv(path.with_suffix(".graph.csv"),index=False)
            torch.save(states,path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            print(h,seed,round(perf_counter()-start,1),flush=True)
            del obj,arms,stream


if __name__=="__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(list(map(int,sys.argv[1:])) or range(4))
