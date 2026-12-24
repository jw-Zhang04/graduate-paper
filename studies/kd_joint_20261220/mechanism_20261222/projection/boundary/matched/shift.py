"""Exploratory. Split test logit changes into shared, person-dependent and within-action terms."""
import numpy as np
import pandas as pd
from matched_score import HERE, P, DATA, SEEDS, manifest


def components(x, people, labels):
    # Use equal people, equal actions per person, then equal windows for each action.
    _,u = np.unique(people,return_inverse=True)
    k = x.shape[1]
    g = u*k+labels
    count = np.bincount(g)
    assert count.min()>0 and len(count)==(u.max()+1)*k
    x = x-x.mean(1,keepdims=True)
    centers = np.zeros((len(count),k))
    np.add.at(centers,g,x/count[g,None])
    mu = centers.reshape(-1,k,k).mean(0)
    def ms(z):
        return np.average((z*z).sum(1),weights=1/count[g])
    a,b,c = ms(mu[labels]), ms(centers[g]-mu[labels]), ms(x-centers[g])
    np.testing.assert_allclose(a+b+c,ms(x),rtol=1e-10)
    return a,b,c


def direction(z):
    z = z-z.mean(1,keepdims=True)
    norm = np.linalg.norm(z,axis=1,keepdims=True)
    assert norm.min()>0
    return z/norm


def compare(df):
    keys = ["ds","h","seed","people"]
    metrics = ["shared","between","within"]
    rows = []
    for (split,scale),data in df.groupby(["split","scale"]):
        x = data.pivot(index=keys,columns="arm",values=metrics)
        w = x.index.get_level_values("people")
        def pool(group):
            return x.mul(w,axis=0).groupby(level=group).sum().div(
                pd.Series(w,index=x.index).groupby(level=group).sum(),axis=0)
        by_ds = pool(["ds"])
        by_ds.loc["mean"] = by_ds.mean()
        for ref in ("Fold","Dose"):
            if ref not in data.arm.values:
                continue
            def ratio(t):
                return np.sqrt(t.xs("P2",axis=1,level=1)/t.xs(ref,axis=1,level=1))
            folds = ratio(pool(["ds","h"]))
            seeds = ratio(pool(["ds","seed"]))
            for ds,series in ratio(by_ds).iterrows():
                def count(t):
                    v = t if ds=="mean" else t.loc[ds]
                    return (v.between<v.within).sum()
                rows.append([split,scale,ref,ds,*series,count(folds),count(seeds)])
    return pd.DataFrame(rows,columns=["split","scale","ref","ds",*metrics,"folds","seeds"])


def main():
    rows = []
    parts = pd.read_csv(HERE/"folds.csv")
    for ds in DATA:
        t = manifest(ds)
        for split,root,arms in [("original",P,["Fold","P2"]),("new",HERE,["Fold","P2","Dose"])]:
            if split=="new":
                t["fold"] = t.person.map(parts[parts.ds==ds].set_index("person").fold)
            with np.load(root/f"{ds}.npz") as bank:
                for h,held in t.groupby("fold"):
                    for seed in SEEDS:
                        prefix = f"fold{h}_{seed}_"
                        base = bank[prefix+"LS10"].astype(float)
                        for arm in arms:
                            z = bank[prefix+arm].astype(float)
                            for scale,x in (("logits",z-base),("unit",direction(z)-direction(base))):
                                rows.append([split,scale,ds,h,seed,arm,held.person.nunique(),
                                             *components(x,held.person.values,held.y.values)])
    df = pd.DataFrame(rows,columns="split scale ds h seed arm people shared between within".split())
    df.to_csv(HERE/"shift.csv",index=False)
    results = compare(df)
    results.to_csv(HERE/"shift_ratios.csv",index=False)
    print(results.round(5).to_string(index=False))


if __name__=="__main__":
    main()
