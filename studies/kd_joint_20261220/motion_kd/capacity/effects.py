"""Contrasts within each person, seed and outer fit. Only held-out people are bootstrapped."""
import sys
import numpy as np
import pandas as pd

from score_width import OUT,WIDTHS,ce,wisdm

AXES = ["fold","person","seed"]
METRICS = ["F1","acc","NLL","KL","binary","residual","agreement"]
NAMES = {"MOT":["down","up","walk","jog","stand","sit"],"WISDM":["walk","jog","stairs","sit","stand"]}


def contrasts(s,dest):
    rows = []
    for view,g in s.groupby("view"):
        n = g.person.nunique()
        draws = np.random.default_rng(20261222).multinomial(n,np.full(n,1/n),size=20000)/n
        table = {k:a.set_index(AXES)[METRICS].sort_index()
                 for k,a in g.groupby(["stop","width","arm"])}
        assert all(t.index.equals(next(iter(table.values())).index) for t in table.values())
        periods = {}
        for stop in ("common","late"):
            widths = {}
            for w in WIDTHS:
                levels = {a:t for (st,sw,a),t in table.items() if (st,sw)==(stop,w)}
                for a in ("25","50"):
                    e,h,d = [levels[name+a] for name in "EHD"]
                    levels["E-H"+a] = e-h
                    levels["H-D"+a] = h-d
                    levels["E-CE"+a] = e-levels["CE"]
                levels["detail_x_weight"] = levels["E-H50"]-levels["E-H25"]
                widths[w] = pd.concat(levels,axis=1)
            widths["wide-base"] = widths["wide"]-widths["base"]
            widths["base-small"] = widths["base"]-widths["small"]
            periods[stop] = pd.concat(widths,axis=1)
        periods["late-common"] = periods["late"]-periods["common"]
        for stop,table in periods.items():
            per = table.groupby("person").mean()
            means = per.mean()
            assert np.isfinite(per).all().all()
            folds,seeds = [table.groupby(a).mean() for a in ("fold","seed")]
            lo,hi = np.full((2,len(means)),np.nan)
            if view!="train":
                lo,hi = np.quantile(draws@per.to_numpy(),[.025,.975],axis=0)
            stats = np.stack([means,lo,hi,(per>1e-9).sum(),(per< -1e-9).sum(),(folds>1e-9).sum(),
                              (seeds>1e-9).sum(),seeds.min(),seeds.max()],axis=1)
            rows.extend((view,stop,*key,n,*vals) for key,vals in zip(means.index,stats,strict=True))
    out = pd.DataFrame(rows,columns="view stop width term metric people mean lo hi up down folds_up seeds_up seed_min seed_max".split())
    for col in ("up","down","folds_up","seeds_up"):
        out[col] = out[col].astype(int)
    out.to_csv(dest/"contrasts.csv",index=False)
    print(out.query("term=='E-H50' and stop=='common' and metric=='F1' and view!='train'").round(3).to_string(index=False))


def scoring_index(ds,dest):
    d = pd.read_csv((dest if ds=="WISDM" else ce.OUT/ds)/"index.csv.gz")
    if ds=="MOT":
        last = d.groupby(["person","y","trial"]).score.transform("any")
        d["view"] = np.select([d.score,~last],["index","other"],default="excluded")
    else:
        d["view"] = "external"
    return d


def changes(ds,dest,s):
    d = scoring_index(ds,dest)
    rows = []
    for h,g in d.groupby("fold"):
        parts = [(v,u,group.y.to_numpy(),g.index.get_indexer(group.index))
                 for (v,u),group in g.groupby(["view","person"]) if v!="excluded"]
        for seed in ce.SEEDS:
            with np.load(dest/f"fold{h}_{seed}"/"predictions.npz") as f:
                pred = {key:f[key] for key in f.files}
            for stop in ("common","late"):
                for width in WIDTHS:
                    k = len(NAMES[ds])
                    for w in ("25","50"):
                        tags = [f"{stop}_{width}_{a}{w}" for a in ("H","E")]
                        for view,u,y,i in parts:
                            a,b = [pred[t][i] for t in tags]
                            assert (a<k).all() and (b<k).all()
                            for c,name in enumerate(NAMES[ds]):
                                mask = y==c
                                x,z = a[mask],b[mask]
                                fix = ((x!=c)&(z==c)).sum()
                                harm = ((x==c)&(z!=c)).sum()
                                extra = ((x!=c)&(z!=c)&(x!=z)).sum()
                                assert fix+harm+extra==(x!=z).sum()
                                rows.append((view,h,u,seed,stop,width,int(w),name,len(x),fix,harm,extra,
                                             100*(x==c).mean(),100*(z==c).mean(),100*(fix-harm)/len(x)))
    keys = ["view","fold","person","seed","stop","width","weight"]
    ct = pd.DataFrame(rows,columns=keys+"action n fix harm wrong_switch H_recall E_recall net_pp".split())
    ct.to_csv(dest/"changes.csv.gz",index=False)
    agg = ct.groupby(["view","stop","width","weight","action"]).agg(
        H=("H_recall","mean"),E=("E_recall","mean"),net=("net_pp","mean"),
        windows_seeds=("n","sum"),fix=("fix","sum"),harm=("harm","sum"),wrong_switch=("wrong_switch","sum"))
    agg.to_csv(dest/"actions.csv")
    for weight,g in ct.groupby("weight"):
        per = g.groupby(keys[:-1])[["fix","harm","n"]].sum()
        wide = s[s.arm.isin([f"H{weight}",f"E{weight}"]) & s.view.ne("train")].pivot(
            index=keys[:-1],columns="arm",values="acc").sort_index()
        np.testing.assert_allclose((per.fix-per.harm)*100/per.n,wide.iloc[:,0]-wide.iloc[:,1],atol=1e-10)


if __name__=="__main__":
    ds = sys.argv[1]
    dest = {"MOT":OUT,"WISDM":wisdm.DEST}[ds]
    scores = pd.read_csv(dest/"scores.csv.gz")
    contrasts(scores,dest)
    changes(ds,dest,scores)
