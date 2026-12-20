"""Person-paired changes. Intervals condition on the fitted models and the observed folds."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent/"results"


def summarize(ds):
    path = OUT/ds
    scores = pd.read_csv(path/"scores.csv.gz")
    people = pd.read_csv(path/"people.csv")
    fits = pd.read_csv(path/"training_check.csv")
    stops = pd.read_csv(path/"stopping.csv").query("h>=0")
    f1 = scores.pivot(index=["person","h","seed"],columns="run",values="f1")
    nll = scores.pivot(index=["person","h","seed"],columns="run",values="nll")
    assert not f1.isna().any().any() and not nll.isna().any().any()
    np.testing.assert_allclose(f1.indexed,f1.equal_indexed)
    pairs = [("dense","archive"), ("indexed","archive"), ("rule","archive"),
             ("dense","indexed"), ("rule","indexed"), ("equal_dense","equal_indexed")]
    if "restricted" in f1:
        pairs += [("indexed","restricted"), ("dense","restricted"),
                  ("equal_indexed","equal_restricted"), ("equal_dense","equal_restricted")]
    dfs = []
    for a,b in pairs:
        delta = (f1[a]-f1[b]).rename("delta")
        ind = delta.groupby(["person","h"]).mean().reset_index()
        ind["dnll"] = (nll[a]-nll[b]).groupby(["person","h"]).mean().to_numpy()
        seed = delta.groupby("seed").mean()
        assert len(ind)==people.person.nunique()
        dfs.append(ind.assign(ds=ds,contrast=a+"-"+b,seeds_up=int(seed.gt(0).sum()),seeds=len(seed)))
    metrics = []
    for pool,g in fits.groupby("pool"):
        c = stops[stops.pool==pool]
        t = people[people.run==pool]
        metrics.append(dict(ds=ds,pool=pool,train_common=g.common_f1.mean(),test=t.f1.mean(),
                            gap=g.common_f1.mean()-t.f1.mean(),test_nll=t.nll.mean(),
                            min_step=int(c.step.min()),max_step=int(c.step.max()),
                            nll_rise=c.rise.mean(),rise_folds=int((c.rise>0.01).sum()),
                            folds=len(c),picked=int(c.chosen.sum())))
    return pd.concat(dfs), pd.DataFrame(metrics)


def compare(frame):
    rng = np.random.default_rng(20261221)
    res = []
    for key,g in frame.groupby("contrast",sort=False):
        # Sample people within each dataset. Each person's paired scores travel together.
        chunks = {ds:part for ds,part in g.groupby("ds")}
        draws = {}
        for ds,t in chunks.items():
            x = t.delta.to_numpy()
            draws[ds] = rng.choice(x,(20000,len(t)),replace=True).sum(1)
        if len(chunks)>1:
            chunks["all"] = g
            draws["all"] = sum(draws.values())
        for ds,t in chunks.items():
            low,high = np.quantile(draws[ds]/len(t),[.025,.975])
            folds = t.groupby(["ds","h"]).delta.mean()
            res.append(dict(ds=ds,contrast=key,people=len(t),mean=t.delta.mean(),
                            low=low,high=high,median=t.delta.median(),up=int(t.delta.gt(0).sum()),
                            folds_up=int(folds.gt(0).sum()),folds=len(folds),
                            seeds_up=t.seeds_up.iat[0] if ds!="all" else None,
                            seeds=t.seeds.iat[0] if ds!="all" else None,
                            dnll=t.dnll.mean(),lower_nll=int(t.dnll.lt(0).sum())))
    return pd.DataFrame(res)


if __name__=="__main__":
    names = sys.argv[1:] or ["USC","MOT","REALDISP","PAMAP2"]
    pairs,training = zip(*(summarize(ds) for ds in names))
    frame = pd.concat(pairs,ignore_index=True)
    diagnostics = pd.concat(training,ignore_index=True)
    table = compare(frame)
    if not sys.argv[1:]:
        table.to_csv(OUT/"comparisons.csv",index=False)
        frame.to_csv(OUT/"changes.csv",index=False)
        diagnostics.to_csv(OUT/"overfitting.csv",index=False)
    print(table.round(3).to_string(index=False))
    print(diagnostics.round(3).to_string(index=False))
