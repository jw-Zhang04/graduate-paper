"""Read-only summaries of the original and replayed scores. All F1 values are percentages."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
DEST = HERE/"results"
OUT = HERE.parent/"selection"/"results"
COMMON = ["CE","E2","PG2"]
METRICS = ["F1","NLL"]
READS = [150,300,450,600]


def summarize(ds):
    rows = pd.read_csv(DEST/f"{ds}_paths.csv.gz")
    inner = rows[rows.h!=rows.v]
    curve = inner[inner.step.isin(READS)]
    # Each user occurs in three fold pairs and both seed streams at every scheduled read.
    assert curve.groupby(["arm","split","step","person"]).size().eq(6).all()
    means = curve.groupby(["arm","split","step"])[METRICS].mean()
    by_fold = curve[curve.split=="valid"].groupby(["arm","step","v"])[METRICS].mean()
    diff = by_fold.xs(600,level="step")-by_fold.xs(300,level="step")
    assert diff.notna().all().all()
    orig = pd.read_csv(OUT/ds/"inner.csv.gz")
    e1 = orig[(orig.arm=="E1")&orig.seed.isin([8101,8102])]
    keys = ["h","v","person","seed","step","n"]
    v = inner[inner.split=="valid"].merge(e1[keys],on=keys,validate="many_to_one")
    cells = pd.concat([e1,v])
    assert cells.groupby(keys).arm.nunique().eq(8).all() and len(cells)==len(e1)*8
    factorial = cells.groupby("arm")[METRICS].mean()
    p = cells.pivot(index=keys,columns="arm",values="F1")
    effects = []
    for factor,fixed,hi,lo in [("weight","T1","T1a50","E1"),("weight","T2","E2","T2a25"),
                               ("T","a25","T2a25","E1"),("T","a50","E2","T1a50")]:
        delta = p[hi]-p[lo]
        users = delta.groupby("person").mean()
        by_seed = delta.groupby("seed").mean()
        effects.append(dict(factor=factor,fixed=fixed,F1=users.mean(),seed8101=by_seed[8101],
                            seed8102=by_seed[8102],down=(users<0).sum(),people=len(users)))
    effects = pd.DataFrame(effects).set_index(["factor","fixed"])
    main = pd.read_csv(OUT/ds/"outer.csv.gz")
    main = main[main.arm.isin(COMMON)]
    original = main[main.v>=0]
    assert original.h.eq(original.v).all()
    extra = rows[rows.split=="outer"]
    # Include the unmodified MotionSense fold that already stopped at 600.
    uniform = pd.concat([original[original.step==600],extra[extra.step==600]])
    ids = ["h","person","seed","arm","n"]
    assert not uniform.duplicated(ids).any()
    assert original.set_index(ids).index.sort_values().equals(uniform.set_index(ids).index.sort_values())
    paired = main.assign(split=np.where(main.v<0,"train","outer"))
    assert paired.groupby(["person","arm","split"]).size().unstack().eq({"outer":6,"train":18}).all().all()
    outer = paired.groupby(["arm","split"])[METRICS].mean().unstack().swaplevel(axis=1)
    outer["600","F1"] = uniform.groupby("arm").F1.mean()
    outer["600","NLL"] = uniform.groupby("arm").NLL.mean()
    outer.columns = ["_".join(c) for c in outer.columns]
    return means,diff,factorial,outer,effects


if __name__=="__main__":
    tables = {ds:summarize(ds) for ds in ["KU","MOT","WISDM"]}
    for i,name in enumerate(["learning","validation_600_minus_300","original_step","outer","effects"]):
        out = pd.concat({ds:tabs[i] for ds,tabs in tables.items()},names=["ds"])
        out.to_csv(DEST/(name+".csv"),float_format="%.8f")
        if i>=2:
            print(out.round(4))
    full = pd.read_csv(DEST/"full_replay.csv.gz")
    single = full.groupby(["ds","stage","split","y"]).recall.mean().groupby(
        ["ds","stage","split"]).mean().unstack().rename(columns={"outer":"outer_9101","train":"train_9101"})
    hist = pd.read_csv(HERE.parent/"action_review/results/recognition.csv")
    full_six = hist[hist.source=="full"].assign(stage=lambda x:x.arm.str.lower())
    single["outer_six"] = full_six.groupby(["ds","stage"]).recall.mean()
    assert single.shape==(8,3) and single.notna().all().all()
    single.to_csv(DEST/"full.csv",float_format="%.8f")
    print(single.round(4))
