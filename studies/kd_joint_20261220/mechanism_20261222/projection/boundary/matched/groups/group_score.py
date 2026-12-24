"""Compare group interventions, not ensembles. Old split evaluation stays in action_check."""
import numpy as np
import pandas as pd
from partitions import VIRTUAL
from readouts import (HERE, M, DATA, LABELS, SEEDS, INDEX, ACTIONS, evaluation, metrics, describe,
                      components, direction, weights, save)

PARTS = ["shared","between","within"]
FIELDS = ["move","harm","fix","F1","acc","follow","NLL",*ACTIONS[:5]]
ARMS = ["Real","Base",*VIRTUAL,"Random","P2","R1Full","SignalFull","Dose"]
PAIRS = ([("Real",a) for a in ["Random","R1","R2","Mass","Block","Half","Signal","Base"]]+
         [("Random","Base"),("Block","Base"),("Signal","Base"),("Half","Base"),("Mass","Base"),
          ("P2","R1Full"),("P2","SignalFull"),("P2","Dose")])


def by_action(delta,t,names):
    # Separate native classes before averaging up/down, so their mean difference is not
    # counted as a within-action fluctuation.
    k = len(names)
    p = np.unique(t.person.values,return_inverse=True)[1]
    g = p*k+t.y.values
    n = np.bincount(g)
    x = delta-delta.mean(1,keepdims=True)
    centers = np.zeros((len(n),k))
    np.add.at(centers,g,x/n[g,None])
    within = np.bincount(g,weights=np.square(x-centers[g]).sum(1))/n
    c = centers.reshape(-1,k,k)
    mu = c.mean(0)
    vals = np.c_[np.square(mu).sum(1),np.square(c-mu).sum(2).mean(0),within.reshape(-1,k).mean(0)]
    np.testing.assert_allclose(vals.mean(0),components(delta,t.person.values,t.y.values),atol=1e-10)
    out = dict(zip(names,vals))
    if "up" in out:
        out["stairs"] = (out["up"]+out["down"])/2
    return {"all":vals.mean(0),**{name:out[name] for name in ACTIONS[:5]}}


def score(ds):
    people,shifts = [],[]
    frame = evaluation(ds,True)
    train = pd.read_csv(HERE/f"{ds}_training.csv")
    assert len(train)==192 and train.mean_err.max()<1e-7 and train.match_error.max()<1e-7
    assert train.groupby(["h","seed"]).common.nunique().eq(1).all()
    np.testing.assert_allclose(train.rms*train.scale,train.common,atol=1e-10)
    info = train.set_index(["h","seed","arm"])
    with np.load(M/"offline.npz") as f:
        raw = f[ds+"_direct"]
    with np.load(M/f"{ds}.npz") as old, np.load(HERE/f"{ds}.npz") as bank:
        for h,t in frame.groupby("fold"):
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                z0 = old[stem+"LS10"].astype(float)
                y = t.y.values
                p0 = z0.argmax(1)
                z = {a:bank[stem+a].astype(float) for a in VIRTUAL}
                for a in ("R1","Signal"):
                    name = a+"Full"
                    if info.loc[(h,seed,a),"scale"]==1:
                        z[name] = z[a]
                    else:
                        z[name] = bank[stem+name].astype(float)
                for a,label in (("Real","P2"),("Base","Dose")):
                    z[label] = old[stem+label].astype(float)
                    if stem+a in bank:
                        z[a] = bank[stem+a].astype(float)
                    else:
                        assert abs(info.loc[(h,seed,"Real"),"scale"]-1)<1e-9
                        z[a] = z[label]
                for a,x in z.items():
                    meta = dict(ds=ds,h=h,seed=seed,arm=a)
                    assert x.shape==z0.shape and np.isfinite(x).all()
                    for scale,delta in (("logits",x-z0),("unit",direction(x)-direction(z0))):
                        for action,vals in by_action(delta,t,LABELS[ds].split()).items():
                            shifts.append(dict(**meta,scale=scale,action=action,people=t.person.nunique(),
                                               **dict(zip(PARTS,vals))))
                    for person,ix in t.groupby("person").indices.items():
                        row,act = metrics(y[ix],x[ix],raw[t.index.values[ix]],LABELS[ds].split())
                        pred = x[ix].argmax(1)
                        correct,now = p0[ix]==y[ix],pred==y[ix]
                        people.append(dict(**meta,person=person,**row,move=100*(pred!=p0[ix]).mean(),
                            harm=100*(correct&~now).mean(),fix=100*(~correct&now).mean(),
                            **{j:act[j][0] for j in ACTIONS[:5]}))
    def add_mean(data,keys):
        df = pd.DataFrame(data)
        avg = df[df.arm.isin(["R1","R2"])].groupby(keys).mean(numeric_only=True).reset_index()
        return pd.concat([df,avg.assign(arm="Random")],ignore_index=True)
    return (add_mean(people,INDEX),add_mean(shifts,["ds","h","seed","scale","action"]),train)


def selection(shifts):
    rows = []
    def ratios(x,y):
        rel = np.sqrt(x/y)
        return np.column_stack([rel,rel[:,1]/rel[:,2]])
    for scale,t in shifts.groupby("scale"):
        cache = {}
        for ds,g in t.groupby("ds"):
            counts = g.groupby("h").people.first().values
            w = weights(ds,counts)
            for a,part in g.groupby("arm"):
                x = part.sort_values(["h","seed"])[PARTS].to_numpy().reshape(4,6,3)
                folds = x.mean(1)
                cache[ds,a] = (np.average(folds,0,weights=counts), w@x.reshape(24,3),folds,
                               np.average(x,0,weights=counts))
        for a,ref in PAIRS:
            fold_runs,seed_runs = [],[]
            for ds in (*DATA,"mean"):
                if ds=="mean":
                    left,right = [(np.mean([cache[d,arm][0] for d in DATA],0),
                                   np.mean([cache[d,arm][1] for d in DATA],0)) for arm in (a,ref)]
                    folds,seeds = np.vstack(fold_runs),np.vstack(seed_runs)
                else:
                    left,right = cache[ds,a],cache[ds,ref]
                    folds,seeds = ratios(left[2],right[2]),ratios(left[3],right[3])
                    fold_runs.append(folds)
                    seed_runs.append(seeds)
                pt = ratios(left[0][None,:],right[0][None,:])[0]
                boot = ratios(left[1],right[1])
                lo,hi = np.quantile(boot,[.025,.975],axis=0)
                rows.append([scale,a+"-"+ref,ds,*pt,*lo,*hi,
                             (folds[:,3]<1).sum(),(seeds[:,3]<1).sum()])
    cols = PARTS+["ratio"]
    return pd.DataFrame(rows,columns=["scale","pair","ds",*cols,*[x+"_lo" for x in cols],
                                      *[x+"_hi" for x in cols],"folds_lower","seeds_lower"])


def comparisons(df):
    effects = []
    for a,b in PAIRS:
        delta = df[df.arm==a].set_index(INDEX)[FIELDS]-df[df.arm==b].set_index(INDEX)[FIELDS]
        np.testing.assert_allclose(delta.acc,delta.fix-delta.harm,atol=1e-10)
        effects.append(describe(delta.reset_index(),FIELDS).assign(pair=a+"-"+b))
    return pd.concat(effects,ignore_index=True)


def main():
    people,shifts,train = (pd.concat(g,ignore_index=True) for g in zip(*(score(ds) for ds in DATA)))
    assert len(people)==112*6*len(ARMS) and len(shifts)==96*2*6*len(ARMS)
    old = pd.read_csv(M/"people.csv.gz")
    cols = ["F1","acc","NLL","move","fix","harm"]
    for arm in ["P2","Dose"]:
        def view(t):
            return t[t.arm==arm].set_index(INDEX).sort_index()[cols]
        np.testing.assert_allclose(view(people),view(old),rtol=0,atol=1e-7)
    save(people,"group_people")
    save(shifts,"shifts")
    ratios = selection(shifts[shifts.action=="all"])
    ratios.to_csv(HERE/"selectivity.csv",index=False)
    actions = pd.concat([selection(shifts[shifts.action==a]).assign(action=a) for a in ACTIONS[:5]])
    actions.to_csv(HERE/"action_selectivity.csv",index=False)
    contrasts = comparisons(people)
    contrasts.to_csv(HERE/"contrasts.csv",index=False)
    baseline = old[old.arm=="LS10"].set_index(INDEX)[cols]
    checks = [describe((t.set_index(INDEX)[cols]-baseline).reset_index(),cols).assign(arm=arm)
              for arm,t in people.groupby("arm")]
    pd.concat(checks).to_csv(HERE/"against_ls.csv",index=False)
    levels = people.groupby(["ds","arm"])[FIELDS].mean().reset_index()
    mean = levels.groupby("arm")[FIELDS].mean().reset_index().assign(ds="mean")
    pd.concat([levels,mean]).to_csv(HERE/"levels.csv",index=False)
    print(mean.round(4).to_string(index=False))
    print(ratios.query("ds=='mean' and scale=='logits'").round(4).to_string(index=False))
    print(train.groupby("arm")[["purity","rms","scale","between_share","mass_max"]].mean().round(4))


if __name__=="__main__":
    main()
