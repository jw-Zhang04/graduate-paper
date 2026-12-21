"""Joint-training pathways and out-of-person mistakes of the actual cross-fitting teachers."""
import sys
import numpy as np
import pandas as pd

from probe import factorial,summarize
from effects import scoring_index,ce,wisdm,WIDTHS,NAMES,OUT,METRICS
from ledger import credit
from run import votes,OUT as FIRST
from model import load
from subset import select

KEYS = ["view","fold","person","seed","width"]


def pathways(dest):
    full = pd.read_csv(dest/"scores.csv.gz").query("stop=='common'")
    new = pd.read_csv(dest/"routed.csv.gz")
    table = pd.concat([full,new],ignore_index=True)
    table.groupby(["view","width","arm"])[METRICS].mean().to_csv(dest/"routes.csv")
    levels = {name:t.set_index(KEYS)[METRICS].sort_index() for name,t in table.groupby("arm")}
    hh,he,eh,ee = [levels[name] for name in ["H50","HE50","EH50","E50"]]
    diff = factorial(hh,he,eh,ee)
    diff.update({"HE-HH":he-hh,"EH-HH":eh-hh,"HE-EE":he-ee,"EH-EE":eh-ee,"EH-HE":eh-he})
    for name in ["CE","D25","E25","H25"]:
        diff["HE-"+name] = he-levels[name]
        diff["EH-"+name] = eh-levels[name]
    for name in ["E50","H50","CE","E25","HE50","EH50"]:
        diff["PSD-"+name] = levels["PSD"]-levels[name].loc[levels["PSD"].index]
    summarize(diff,dest/"route_effects.csv")
    return levels


def trace(ds,dest,levels):
    d = scoring_index(ds,dest)
    _,votes_n,rival = votes(d,FIRST if ds=="MOT" else dest)
    k = len(NAMES[ds])
    rows,split = [],[]
    steps = pd.read_csv(dest/"steps.csv",index_col="fold").common
    for h,g in d.groupby("fold"):
        for seed in ce.SEEDS:
            path = dest/f"fold{h}_{seed}"
            _,meta = load(path/f"base_PSD_{steps[h]}.pt")
            info = meta["psd"]
            gap = np.log(np.array(info["dist"])+1e-12)-np.log(np.array(info["sup"])+1e-12)
            np.testing.assert_allclose(info["gap"],gap)
            assert info["boundary"]==select(gap)
            split.append([h,seed,info["boundary"],*gap,*info["dist"],*info["sup"]])
            with np.load(path/"predictions.npz") as old,np.load(path/"routed.npz") as new:
                pred = {t:a[t] for a in (old,new) for t in a.files if t.startswith("common_")}
            for (v,u),group in g.groupby(["view","person"]):
                if v=="excluded":
                    continue
                j = group.index
                i = g.index.get_indexer(j)
                y = group.y.to_numpy()
                count,other = votes_n[j],rival[j]
                for width in WIDTHS:
                    prefix = "common_"+width+"_"
                    a = pred[prefix+"H50"][i]
                    for name in ("E50","HE50","EH50"):
                        b = pred[prefix+name][i]
                        part = credit(y,a,b,k)
                        ix = (v,h,u,seed,width)
                        expected = levels[name].at[ix,"F1"]-levels["H50"].at[ix,"F1"]
                        np.testing.assert_allclose(part.sum(),expected,atol=1e-9)
                        fix,harm = (a!=y)&(b==y),(a==y)&(b!=y)
                        for number in range(4):
                            take = count==number
                            same = (take&harm&(b==other)).sum() if number>=2 else None
                            escape = (take&fix&(a==other)).sum() if number>=2 else None
                            rows.append((*ix,name,number,take.sum(),(take&fix).sum(),(take&harm).sum(),
                                         same,escape,part[take].sum()))
    pd.DataFrame(split,columns=["fold","seed","boundary"]+[a+str(i) for a in ("gap","dist","sup")
                 for i in range(1,5)]).to_csv(dest/"psd.csv",index=False)
    t = pd.DataFrame(rows,columns=KEYS+"arm votes windows fix harm same escape F1".split())
    t.to_csv(dest/"vote_people.csv.gz",index=False)
    index = ["view","width","arm","votes"]
    agg = t.groupby(index).agg(windows=("windows","sum"),fix=("fix","sum"),harm=("harm","sum"),
                               same=("same","sum"),escape=("escape","sum"),F1=("F1","mean"))
    assert (agg.windows%len(ce.SEEDS)==0).all()
    agg.windows //= len(ce.SEEDS)
    agg.loc[agg.index.get_level_values("votes")<2,["same","escape"]] = np.nan
    agg.to_csv(dest/"votes.csv")
    if ds=="MOT":
        prior = pd.read_csv(FIRST.parent/"reliability"/"results"/"votes.csv").query("pair=='E-H'").set_index(["view","votes"])
        g = agg.xs(("base","E50"),level=("width","arm"))
        assert len(prior)==len(g)==8
        np.testing.assert_allclose(g[["windows","fix","harm","F1"]],prior.loc[g.index,
            ["windows","fixed","lost","f1_part"]],atol=1e-9)


if __name__=="__main__":
    ds = sys.argv[1]
    dest = {"MOT":OUT,"WISDM":wisdm.DEST}[ds]
    trace(ds,dest,pathways(dest))
