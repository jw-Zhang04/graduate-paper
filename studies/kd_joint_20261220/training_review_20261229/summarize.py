"""Describe complete inner grids. Do not test or select on outer scores."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GRID = ["width","epochs","lr","dropout","arm"]
KEY = ["ds","h","v","person","seed"]


def read(ds):
    files = sorted((HERE/"inner").glob(f"{ds}_*.csv.gz"))
    assert len(files) == 12
    d = pd.concat(map(pd.read_csv,files),ignore_index=True)
    folds = pd.read_csv(ROOT/"mechanism_20261222/projection/boundary/matched/folds.csv").query("ds==@ds")
    assert set(d.person)==set(folds.person) and set(d.seed)=={24101,24102}
    assert d.v.eq(d.person.map(folds.set_index("person").fold)).all()
    assert (np.sort(d[["a","b","v","h"]],axis=1)==np.arange(4)).all()
    assert d.F1.between(0,100).all() and d.ds.eq(ds).all()
    assert not d.duplicated(KEY+GRID+["quarter"]).any()
    assert d.groupby(KEY).size().eq(39*4).all() and d.groupby("person").size().eq(3*2*39*4).all()
    assert d.groupby(GRID+["quarter"]).size().eq(len(folds)*6).all()
    path = ROOT/"review_20261227/comparison/reference/validation"
    old = pd.concat([pd.read_csv(f) for f in path.glob(f"{ds}_??.csv.gz")],ignore_index=True)
    old = old[old.config.isin(["CE","LS10_0","Mass_0"])].copy()
    old["arm"] = old.config.str.split("_").str[0]
    matched = old.groupby(KEY).size()
    assert matched.eq(12).all() and matched.index.equals(d.groupby(KEY).size().index)
    assert not old.duplicated(KEY+["arm","steps"]).any()
    return d,old


def summarize(d,old):
    # Each subject is validated under three choices of the absent outer fold.
    inner = d.groupby(["ds","h",*GRID,"quarter"]).F1.mean().unstack().reset_index()
    avg = d.groupby(["ds",*GRID,"quarter"]).F1.mean().unstack()
    avg.columns = ["q1","q2","q3","end"]
    avg["last_change"] = avg.end-avg.q3
    avg.reset_index().to_csv(HERE/"curves.csv",index=False,float_format="%.6f")
    keys = ["ds","h","width","arm"]
    main = inner[inner.dropout>0]
    assert main.groupby(keys).size().eq(4).all()
    picked = main.sort_values([4,"epochs","lr"],ascending=[False,True,True]).drop_duplicates(keys)
    picked[keys+["epochs","lr"]].sort_values(keys).to_csv(HERE/"inner_choices.csv",index=False)
    prior = old.groupby(["ds","arm","steps"]).F1.mean().unstack()
    wide = avg.xs(.15,level="dropout").end.unstack(["epochs","lr"])
    wide.columns = [f"e{ep}_{lr}" for ep,lr in wide.columns]
    comp = wide.xs(1,level="width").join(prior)
    comp.to_csv(HERE/"legacy.csv",float_format="%.6f")
    print(comp.round(3))
    print(picked.groupby(["width","epochs","lr"]).size())
    print("No dropout minus standard")
    print(avg.xs(0,level="dropout").end.sub(avg.xs(.15,level="dropout").end).dropna().round(3))


if __name__ == "__main__":
    parts = [read(ds) for ds in ("KU","MOT","WISDM","AICOS")]
    summarize(*(pd.concat(chunk,ignore_index=True) for chunk in zip(*parts)))
