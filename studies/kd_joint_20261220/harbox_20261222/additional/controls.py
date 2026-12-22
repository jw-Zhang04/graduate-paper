"""HARBox controls using the locked primary training streams and five-class scoring."""
from pathlib import Path
from itertools import combinations
from time import perf_counter
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parents[1]))
from harbox_20261222.analyze import IX, describe
from collect import score, OUT
from fit_harbox import (dataset, cell, key, FOLDS, POINTS, INNER, SEEDS, K, setup,
                        streams, solve, ce, torch, np, pd)
sys.path.insert(0,str(HERE.parents[1]/"mechanism_20261222/motion_teacher/budget/comparators"))
from baselines import ARMS, STEPS, check, coefficient, train_controls, select

BASE = ["CE","deepE25","deepP25","deepE50","deepP50"]
assert K==5 and STEPS==POINTS


def lock(save=False):
    val = pd.read_csv(HERE/"inner.csv.gz",float_precision="round_trip")
    assert set(val.arm)==set(ARMS) and set(val.step)==set(STEPS) and set(val.seed)==set(INNER)
    assert not val.duplicated(["arm","step",*IX]).any()
    assert val.groupby(["h","arm","step"]).size().eq(69*len(INNER)).all()
    win = select(val)
    assert len(win)==4*len(ARMS)
    path = HERE/"selected.csv"
    if save and not path.exists():
        win.to_csv(path)
    pd.testing.assert_series_equal(win,pd.read_csv(path).set_index(["h","arm"]).step)
    return win


def replay(part,held,s,t,ref,query,first):
    tag = held[0] if len(held)==1 else 10+int(key(held))
    path = cell(part,held,s)
    info = json.loads(path.with_suffix(".json").read_text())
    assert (info["h"],info["seed"],info["outer"])==(tag,s,part=="outer")
    assert set(info["fit_people"])==set(t.person)
    schedule = streams(ref,tag,s,max(STEPS),K)
    init,items,rng = schedule
    items[-1][600:] = .0003
    with np.load(path.with_suffix(".input.npz")) as f:
        ids,e = f["ids"],f["deep"]
    np.testing.assert_array_equal(items[0].flatten().cpu().numpy(),ids)
    assert e.dtype==np.float32 and e.shape==(len(ids),K) and e.min()>0
    assert abs(e.sum(1,dtype=float)-1).max()<2e-7
    prefix = init,[v[:600] for v in items],rng
    _,pred,_,_ = solve(ref,t,query,tag,s,600,{"E":e[:600*96]},presentations=prefix)
    with np.load(path.with_suffix(".npz")) as f:
        np.testing.assert_array_equal(pred["E"],f["deepE50_600"])
    return train_controls(t,ref,query,tag,s,schedule,ids,e,first)


def fit(part):
    outer = part=="outer"
    if outer:
        lock()
    path = HERE/(part+".csv.gz")
    if path.exists():
        print("already complete",part)
        return
    d,six = dataset()
    x = torch.from_numpy(ce.worker_args(d.assign(**{"eval":False}),six,{})[0])
    rows,audits,decisions = [],[],{}
    start = perf_counter()
    for held in combinations(FOLDS,1 if outer else 2):
        mask = d.fold.isin(held).to_numpy()
        t = d[~mask].reset_index(drop=True)
        test = d[mask].reset_index(drop=True)
        assert set(t.person).isdisjoint(test.person)
        ref,query = x[~mask],x[mask].cuda()
        for s in (SEEDS if outer else INNER):
            z,diag = replay(part,held,s,t,ref,query,not audits)
            audits.append(diag.assign(excluded=key(held),seed=s,replayed=True))
            for (arm,n),logits in z.items():
                for h in held:
                    v = h if outer else next(a for a in held if a!=h)
                    ix = test.fold==v
                    rows.append(score(test[ix],logits[ix]).assign(h=h,v=v,seed=s,arm=arm,step=n,
                                 split="test" if outer else "validation"))
                if outer:
                    decisions[f"fold{held[0]}_{s}_{arm}_{n}"] = logits.argmax(1).astype("uint8")
            print(part,key(held),s,round(perf_counter()-start,1),flush=True)
    if outer:
        np.savez_compressed(HERE/"decisions.npz",**decisions)
    pd.concat(audits).to_csv(HERE/(part+"_checks.csv"),index=False)
    pd.concat(rows).to_csv(path,index=False)
    if not outer:
        print(lock(save=True).unstack())


def compare(data,picks):
    pairs = [("LS10","CE"),("DKD50","DKD25")]
    for w in ("25","50"):
        pairs.extend([("DKD"+w,b) for b in ("CE","LS10","deepE"+w,"deepP"+w)])
        pairs.extend([("LS10","deep"+a+w) for a in "EP"])
    cuts = {str(n):data[data.step==n] for n in STEPS}
    cuts["own"] = data.merge(picks.reset_index(),validate="m:1")
    cuts["common"] = data.merge(picks.xs("CE",level="arm").reset_index(),validate="m:1")
    stats,levels = [],{}
    for rule,d in cuts.items():
        x = d.set_index(["arm",*IX])[["F1","NLL","acc"]].sort_index()
        assert len(x)==92*6*8 and x.index.is_unique and np.isfinite(x.values).all()
        levels[rule] = x.groupby("arm").mean()
        for a,b in pairs:
            delta = x.loc[a]-x.loc[b]
            for field in ("F1","NLL"):
                stats.append(dict(policy=rule,pair=a+"-"+b,metric=field,**describe(delta[field])))
    return pd.concat(levels,names=["policy"]),pd.DataFrame(stats)


def report():
    win = lock()
    primary = pd.read_csv(OUT/"selected.csv").set_index(["h","arm"]).step
    win = pd.concat([primary[primary.index.get_level_values("arm").isin(BASE)],win])
    d = pd.read_csv(OUT/"scores.csv.gz")
    d = d[(d.split=="test")&d.arm.isin(BASE)]
    new = pd.read_csv(HERE/"outer.csv.gz")
    assert set(new.seed)==set(SEEDS) and set(new.arm)==set(ARMS) and (new.h==new.v).all()
    windows = pd.read_csv(OUT/"windows.csv.gz")
    with np.load(HERE/"decisions.npz") as saved:
        for (h,s,arm,n),g in new.groupby(["h","seed","arm","step"]):
            pred = saved[f"fold{h}_{s}_{arm}_{n}"]
            yhat = np.eye(K)[pred]
            ref = score(windows[windows.fold==h],yhat)
            np.testing.assert_allclose(ref[["person","n","F1","acc"]],
                                       g.sort_values("person")[["person","n","F1","acc"]],rtol=0,atol=1e-10)
    levels,stats = compare(pd.concat([d,new]),win)
    summary = []
    for part,count in [("inner",18),("outer",24)]:
        audit = pd.read_csv(HERE/(part+"_checks.csv"))
        assert audit.replayed.all() and len(audit)==count*6
        assert audit.filter(like="_gradient").count().eq(1).all()
        for n,g in audit.groupby("step"):
            summary.append(dict(part=part,step=n,beta=g.beta.mean(),beta_min=g.beta.min(),beta_max=g.beta.max(),
                                max_abs=g.delta.abs().max(),max_relative=(g.delta/g.prefix_mean).abs().max()))
    pd.DataFrame(summary).to_csv(HERE/"coefficient.csv",index=False)
    levels.to_csv(HERE/"levels.csv")
    stats.to_csv(HERE/"contrasts.csv",index=False)
    print(levels.F1.unstack().round(4))
    print(stats.query("policy=='own' and metric=='F1'").round(4).to_string(index=False))


def synthetic():
    check()
    check(K)
    t = pd.DataFrame(dict(person=np.repeat([1,2],K),y=np.tile(np.arange(K),2)))
    ids = np.arange(1200*96)%len(t)
    beta,_ = coefficient(t,ids,np.full((len(ids),K),1/K))
    assert abs(beta-.8)<1e-7
    people = np.repeat(np.arange(92),len(SEEDS))
    base = pd.DataFrame(dict(person=people,h=people//23,seed=np.tile(SEEDS,92)))
    arms = BASE+ARMS
    fake = pd.concat([base.assign(arm=a,step=n,F1=i+n/100,NLL=.5,acc=80.)
                      for i,a in enumerate(arms) for n in STEPS],ignore_index=True)
    picks = select(fake.assign(split="validation",v=(fake.h+1)%4))
    assert picks.eq(1200).all()
    levels,stats = compare(fake,picks)
    np.testing.assert_allclose(stats.query("pair=='LS10-CE' and metric=='F1'")["mean"],5)
    print("synthetic five-class controls passed")


if __name__=="__main__":
    mode, = sys.argv[1:]
    if mode=="check":
        synthetic()
    elif mode=="report":
        report()
    else:
        assert mode in ("inner","outer")
        setup()
        with torch.cuda.stream(torch.cuda.Stream()):
            fit(mode)
        torch.cuda.synchronize()
