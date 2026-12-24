"""Score independently chosen steps and both matched time points using saved logits."""
from contextlib import ExitStack
import sys
import numpy as np
import pandas as pd

from outer_fit import DS, SEEDS, ARMS, HERE, P, ROOT, original, reuse, frozen, extra_scores
sys.path.insert(0, str(ROOT))
from projection.analyze import weight_draw
from projection.relations.paths.analyze_paths import manifest, LABELS

PAIRS = ["C-LS10","P2-C","P2-RotP","P2-LS10","RotP-C"]
KEY = ["ds","h","person","seed"]


def read(ds):
    choices = frozen(ds)
    table = manifest(ds)
    names = LABELS[ds].split()
    k = len(names)
    log, contrasts = [], []
    with ExitStack() as stack:
        paths = [P/f"{ds}.npz", P/"joint/use"/f"{ds}.npz", HERE.parent/f"{ds}.npz"]
        old, rotated, history = [stack.enter_context(np.load(f)) for f in paths]
        path = HERE/f"{ds}_extra.npz"
        extra = stack.enter_context(np.load(path)) if path.exists() else {}
        for h, frame in table.groupby("fold"):
            plan = choices.loc[h].to_dict()
            for s in SEEDS:
                models = {}
                for n in sorted(set(plan.values())):
                    for arm in ARMS:
                        key = f"fold{h}_{s}_{arm}"
                        if n == original(ds,h):
                            z = (rotated if arm == "RotP" else old)[key]
                        elif reuse(ds,h,n):
                            z = history["p200_"+key]
                        else:
                            z = extra_scores(ds,h,n,key,history,extra)
                        assert z.shape == (len(frame),k) and np.isfinite(z).all()
                        models[arm,n] = z
                for person, ix in frame.groupby("person").indices.items():
                    meta = dict(ds=ds,h=h,person=person,seed=s)
                    y = frame.y.to_numpy()[ix]
                    metrics = {}
                    for (arm,n), raw in models.items():
                        z = raw[ix].astype(float)
                        pred = z.argmax(1)
                        cm = np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
                        cls = 200*cm.diagonal()/(cm.sum(1)+cm.sum(0))
                        metrics[arm,n] = cls.mean(), pred==y
                        if n == plan[arm]:
                            stairs = [names.index(a) for a in ("stairs","up","down") if a in names]
                            nll = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
                            log.append(dict(**meta,arm=arm,steps=n,F1=cls.mean(),acc=100*(pred==y).mean(),
                                            NLL=nll,**dict(zip(names,cls)),
                                            walk_stairs=100*np.isin(pred[y==names.index("walk")],stairs).mean(),
                                            stand_sit=100*(pred[y==names.index("stand")]==names.index("sit")).mean()))
                    for pair in PAIRS:
                        a,b = pair.split("-")
                        i,j = plan[a],plan[b]
                        x,pa = metrics[a,i]
                        z,pb = metrics[b,j]
                        same_a, same_b = x-metrics[b,i][0], metrics[a,j][0]-z
                        fixed = .5*(same_a+same_b)
                        time = .5*((x-metrics[a,j][0])+(metrics[b,i][0]-z))
                        assert abs(x-z-fixed-time) < 1e-10
                        # Post-hoc: use the same clocks across pairs so that component contrasts add up.
                        by_clock = {n: metrics[a,n][0]-metrics[b,n][0] for n in set(plan.values())}
                        common = np.mean([by_clock[n] for n in plan.values()])
                        contrasts.append(dict(**meta,pair=pair,first_step=i,second_step=j,F1=x-z,
                                              at_first=same_a,at_second=same_b,matched=fixed,timing=time,
                                              common=common,at_ls=by_clock[plan["LS10"]],
                                              fix=100*(pa&~pb).mean(),harm=100*(pb&~pa).mean()))
    return pd.DataFrame(log),pd.DataFrame(contrasts)


def effects(df):
    rng = np.random.default_rng(20261224)
    rows = []
    for pair, tab in df.groupby("pair"):
        metrics = ["F1","matched","timing","fix","harm","common","at_ls"]
        series = []
        def record(ds, sub, draws):
            for name, values in zip(metrics, draws):
                avg = sub.groupby("ds")[name].mean().mean()
                by_person = sub.groupby(["ds","person"])[name].mean()
                by_fold = sub.groupby(["ds","h"])[name].mean()
                by_seed = sub.groupby(["ds","seed"])[name].mean()
                rows.append([ds,pair,name,avg,*np.quantile(values,[.025,.975]),len(by_person),
                             (by_person>1e-9).sum(),(by_person< -1e-9).sum(),
                             (by_fold>1e-9).sum(),(by_seed>1e-9).sum()])
        for ds, sub in tab.groupby("ds"):
            users, seeds = weight_draw(rng,sub.person.nunique()), weight_draw(rng,len(SEEDS))
            draws = []
            for metric in metrics:
                x = sub.pivot(index="person",columns="seed",values=metric)[list(SEEDS)].to_numpy()
                draws.append(((users@x)*seeds).sum(1))
            series.append(draws)
            record(ds,sub,draws)
        record("mean",tab,np.mean(series,axis=0))
    return pd.DataFrame(rows,columns="ds pair metric mean low high n up down folds_up seeds_up".split())


if __name__ == "__main__":
    selected, contrasts = zip(*(read(ds) for ds in DS))
    scores = pd.concat(selected,ignore_index=True)
    pairs = pd.concat(contrasts,ignore_index=True)
    assert len(scores)==112*6*4 and len(pairs)==112*6*len(PAIRS)
    assert not scores.duplicated(KEY+["arm"]).any()
    for col in ["F1","common","at_ls"]:
        deltas = pairs.pivot(index=KEY,columns="pair",values=col)
        np.testing.assert_allclose(deltas["C-LS10"] + deltas["P2-C"], deltas["P2-LS10"], atol=1e-9)
        np.testing.assert_allclose(deltas["RotP-C"] + deltas["P2-RotP"], deltas["P2-C"], atol=1e-9)
    for pair in PAIRS:
        a,b = pair.split("-")
        sub = pairs[pairs.pair==pair].set_index(KEY)
        acc = scores.pivot(index=KEY,columns="arm",values="acc")
        np.testing.assert_allclose((acc[a]-acc[b]).reindex(sub.index),sub.fix-sub.harm,atol=1e-9)
    summary = scores.groupby(["ds","arm"])[["F1","acc","NLL"]].mean().reset_index()
    total = summary.groupby("arm")[["F1","acc","NLL"]].mean().reset_index().assign(ds="mean")
    pd.concat([summary,total]).to_csv(HERE/"levels.csv",index=False)
    effects(pairs).to_csv(HERE/"effects.csv",index=False)
    for name,frame in [("people",scores),("contrasts",pairs)]:
        frame.to_csv(HERE/f"{name}.csv.gz",index=False,float_format="%.10g",compression={"method":"gzip","mtime":0})
