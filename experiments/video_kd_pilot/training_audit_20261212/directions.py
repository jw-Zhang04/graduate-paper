"""Directional consistency, effect size, and sensitivity for paired replications."""
import argparse
import numpy as np
import pandas as pd
from collect import read_scores
from partitions import SEEDS
from regroup import OUT
from source_audit import RESULTS

IDS = ["scheme","fold","seed"]
FIELDS = ["f1","auc","acc","nll"]
UNITS = {"seed":["seed"],"split":["scheme"],"fold":["scheme","fold"],
         "split_seed":["scheme","seed"],"model":IDS}
TOL = 1.e-10   # Ignore only tiny differences near the precision of stored score columns.


def describe(design,contrast,epoch,delta):
    assert delta.index.is_unique and np.isfinite(delta.to_numpy()).all()
    size = delta.groupby(["scheme","seed"]).size()
    assert size.eq(4).all() and size.size==len(delta.index.unique("scheme"))*len(delta.index.unique("seed"))
    rows = []
    for field in FIELDS:
        mean = delta[field].mean()
        result = dict(design=design,contrast=contrast,epoch=epoch,metric=field,estimate=mean)
        for unit,cols in UNITS.items():
            x = delta[field].groupby(level=cols).mean().to_numpy()
            np.testing.assert_allclose(mean,x.mean(),rtol=0,atol=1e-12)
            v = x if field!="nll" else -x
            detail = dict(n=len(v),better=int((v>TOL).sum()),tie=int((abs(v)<=TOL).sum()),
                          worse=int((v<-TOL).sum()),median=np.median(x),low=x.min(),high=x.max())
            assert detail["better"]+detail["tie"]+detail["worse"]==len(v)
            if unit in ("seed","split") and len(v)>1:
                leave = (x.sum()-x)/(len(x)-1)
                detail.update(omit_low=leave.min(),omit_high=leave.max())
            result.update({unit+"_"+k:val for k,val in detail.items()})
        rows.append(result)
    return rows


def paired(frame,arm,e=30):
    q = frame[(frame.epoch==e)&(frame.arm==arm)]
    assert len(q)>0 and not q.duplicated(IDS).any()
    return q.set_index(IDS)[FIELDS].sort_index()


def pairs(frame,p,q,design,e=30):
    return describe(design,p+"-"+q,e,paired(frame,p,e)-paired(frame,q,e))


def core():
    rows = []
    main = read_scores(OUT,"primary")
    base = read_scores(RESULTS,"primary")
    old = read_scores(RESULTS,"replay")
    for label,frame in (("F-J",main),("A-E",base),("A-new",base[base.scheme=="A"]),("A-old",old)):
        for epoch in sorted(frame.epoch.unique()):
            rows += pairs(frame,"kd","ce",label,epoch)
        for arm in ("ce","kd"):
            rows += describe(label,arm+"_30-15",30,paired(frame,arm)-paired(frame,arm,15))
    for directory,label,frame in ((OUT,"F-J-first",main),(RESULTS,"A-E-first",base)):
        m = pd.concat([read_scores(directory,"mechanism"),frame[frame.seed.isin(SEEDS[:6])]])
        for a,b in (("kd","ce"),("kd","hard"),("hard","ce"),("kd","shuffle"),("tier","shuffle"),
                    ("kd","tier"),("kd","mean"),("loo","kd"),("loo","ce")):
            rows += pairs(m,a,b,label)
    out = pd.DataFrame(rows)
    # Reconcile the main point estimates to the paired group-resampling analysis.
    ref = pd.read_csv(OUT/"intervals_primary.csv").query("contrast=='kd-ce_30'").set_index("metric")
    point = out.query("design=='F-J' and contrast=='kd-ce' and epoch==30").set_index("metric")
    np.testing.assert_allclose(point.estimate,ref.loc[point.index,"estimate"],rtol=0,atol=1e-10)
    return out


def extra():
    """Report the complete checkpoint sequence on the same six seeds in F–J."""
    rows = []
    p = read_scores(OUT, "primary")
    x = pd.concat([p[p.seed.isin(SEEDS[:6])], read_scores(OUT, "mechanism"),
                   read_scores(OUT, "hybrid"), read_scores(OUT, "pro")],ignore_index=True)
    # One pre-assigned map per seed in all three exchange conditions.
    matched = x.arm.str.startswith("matched")
    x.loc[matched, "arm"] = "matched"
    for a,b in (("kd","shuffle"),("tier","shuffle"),("kd","tier"),("low","high"),
                ("quarter","mean"),("kd","quarter"),("tier","matched"),
                ("matched","shuffle"),("kd","matched")):
        for epoch in sorted(x.epoch.unique()):
            rows += pairs(x,a,b,"F-J-trajectory",epoch)
        gain = (paired(x,a)-paired(x,a,15)) - (paired(x,b)-paired(x,b,15))
        rows += describe("F-J-trajectory",a+"-"+b+"_30-15",30,gain)
    for a in ("kd","shuffle","tier"):
        rows += describe("F-J-trajectory",a+"_30-15",30,paired(x,a)-paired(x,a,15))
    loo = pd.concat([p,x[x.arm=="loo"],read_scores(OUT,"loo_more")])
    for b in ("kd","ce"):
        rows += pairs(loo,"loo",b,"F-J")
    result = pd.DataFrame(rows)
    # Check that both parts account for the full difference, including changes over time.
    rows_by_key = result.pivot(index=["epoch","metric"],columns="contrast",values="estimate")
    for p1,p2 in (("kd-tier","tier-shuffle"),("kd-matched","matched-shuffle")):
        for suffix in ("","_30-15"):
            np.testing.assert_allclose(rows_by_key[p1+suffix]+rows_by_key[p2+suffix],
                                       rows_by_key["kd-shuffle"+suffix],atol=1e-11,equal_nan=True)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--core",action="store_true")
    args = parser.parse_args()
    x = core()
    if not args.core:
        x = pd.concat([x,extra()],ignore_index=True)
    assert not x.duplicated(["design","contrast","epoch","metric"]).any()
    name = "directions_main.csv" if args.core else "directions.csv"
    x.to_csv(OUT/name,index=False)
    print(x.query("design=='F-J' and contrast=='kd-ce' and epoch==30")[
        ["metric","estimate","seed_better","split_better","fold_better","split_seed_better",
         "model_better","seed_omit_low","seed_omit_high","split_omit_low","split_omit_high"]].round(5).to_string(index=False))
