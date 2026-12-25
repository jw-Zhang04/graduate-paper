"""Fixed equal-training predictions. Vary only the target class and source weights."""
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from mix_score import ACTIONS, ARMS, PAIRS, SEEDS, predictions

DS = ["KU", "MOT", "WISDM", "AICOS", "Fordham", "HARTH"]
BASE = ["CE", "LS10", "P3", "Fold"]
DELTA = ["P6-"+b for b in BASE]


def counts(t, pred):
    who, names = pd.factorize(t.person, sort=True)
    y = t.action.to_numpy()
    keep = pd.crosstab(who, y).gt(0).all(axis=1).to_numpy()
    assert pred.shape == (5, len(t)) and pred.min() >= 0 and pred.max() < 5
    cm = np.stack([np.bincount(25*who+5*y+p, minlength=len(names)*25)
                   for p in pred]).reshape(5, len(names), 5, 5)
    return cm[:, keep]


def inputs(archive):
    # Arrays have axes seed, external fold, arm, person (or person-site), truth, prediction.
    parts = {d: [] for d in DS}
    for ext in [False, True]:
        for t,h,s,p in predictions(ext, False):
            pred = np.stack([p["equal", a] for a in ARMS])
            for d,ix in t.groupby("ds").indices.items():
                parts["Fordham" if ext else d].append(counts(t.iloc[ix], pred[:, ix]))
    with ZipFile(archive) as z:
        table = pd.read_csv(z.open("review/inputs/HARTH.csv.gz"), compression="gzip")
    assert len(table)==49027 and table.person.nunique()==22
    with np.load(ROOT/"harth/gates.npz") as z:
        for h,s in PAIRS:
            code = np.stack([z[f"f{h}_{s}_equal_{a}"][:2] for a in ARMS])
            pred = np.where(code>=5, 0, code%5)
            parts["HARTH"].append(np.concatenate([counts(table, p) for p in pred.swapaxes(0,1)],axis=1))

    audit = []
    for d,n in zip(DS,[18,24,48,22,18,17]):
        if d in DS[:4]:
            # All out-of-fold people once per seed. The four folds differ in size.
            cm = np.stack([np.concatenate(parts[d][i::len(SEEDS)], axis=1)
                           for i in range(len(SEEDS))])[:,None]
        else:
            cm = np.stack([parts[d][i::len(SEEDS)] for i in range(len(SEEDS))])
        sites = 2 if d=="HARTH" else 1
        assert cm.shape[2:] == (5,n*sites,5,5)
        totals = cm.sum(-1)
        supports = totals[0,0,0,:n]
        assert (supports>0).all() and (totals==np.tile(supports,(sites,1))).all()
        audit.append([d,n,sites,int(supports.sum()),int(supports.min()),*supports.sum(0)])
        parts[d] = cm
    return parts, pd.DataFrame(audit,columns=["ds","people","sites","windows","min_person_action",*ACTIONS])


def f1(cm):
    return (200*cm.diagonal(axis1=-2,axis2=-1)/(cm.sum(-1)+cm.sum(-2))).mean(-1)


def prior(cm, q):
    if q is None:
        return cm/cm.sum((-2,-1),keepdims=True)
    result = cm/cm.sum(-1,keepdims=True)*q[:,None]
    assert np.allclose(result.sum(-1),q)
    return result


def scenarios(parts):
    weights = {"six": np.ones(6)/6, "internal": np.r_[np.full(4,.25),0,0],
               "external": np.r_[np.zeros(4),.5,.5]}
    weights.update({d:row for d,row in zip(DS,np.eye(6))})
    weights.update({d+"80":.04+.76*row for d,row in zip(DS,np.eye(6))})
    priors = {"observed":None, "equal":np.full(5,.2)}
    priors.update({a+"80":.05+.75*row for a,row in zip(ACTIONS,np.eye(5))})
    rows = []
    for action,q in priors.items():
        by_person, pooled, windows = [],[],[]
        for cm in parts.values():
            joint = prior(cm,q)
            by_person.append(f1(joint).mean(3))
            pooled.append(joint.mean(3))
            windows.append(prior(cm.sum(3),q))
        for source,w in weights.items():
            assert np.isclose(w.sum(),1.)
            def mix(arr):
                return sum(v*a for v,a in zip(w,arr))
            scores = {"person":mix(by_person), "pool_person":f1(mix(pooled)),
                      "pool_window":f1(mix(windows))}
            for mode,v in scores.items():
                assert v.shape==(6,4,5) and np.isfinite(v).all()
                rows.append([mode,source,action,*v.mean((0,1))])
    t = pd.DataFrame(rows, columns=["metric","source","action",*ARMS])
    for b in BASE:
        t["P6-"+b] = t.P6-t[b]
    return t


def verify(t):
    a = t[t.metric=="person"].set_index(["source","action"])
    ref = pd.read_csv(ROOT/"domains.csv").query("case=='equal'").pivot(index="ds",columns="arm",values="F1")
    for d in DS[:4]:
        np.testing.assert_allclose(a.loc[(d,"observed"),ARMS],ref.loc[d,ARMS],rtol=0,atol=1e-8)
    prior_ref = pd.read_csv(ROOT/"harth/prior_summary.csv").query("case=='equal'")
    for d,sites in [("Fordham",["fordham"]),("HARTH",["back","thigh"])]:
        for q in ["observed","equal"]:
            ref = prior_ref[prior_ref.site.isin(sites)].groupby("arm")[q].mean()
            np.testing.assert_allclose(a.loc[(d,q),ARMS],ref[ARMS],rtol=0,atol=1e-8)


def extremes(t):
    rows = []
    for mode,d in t.groupby("metric"):
        source80 = d.source.str.endswith("80")
        action80 = d.action.str.endswith("80")
        subsets = {"action":(d.source=="six") & action80,
                   "source":source80 & (d.action=="equal"),
                   "joint":source80 & action80}
        for family,keep in subsets.items():
            x=d[keep]
            for k in ARMS+DELTA:
                lo,hi = x.loc[x[k].idxmin()],x.loc[x[k].idxmax()]
                rows.append([mode,family,k,lo.source,lo.action,lo[k],hi.source,hi.action,hi[k]])
    return pd.DataFrame(rows,columns="metric family measure min_source min_action min max_source max_action max".split())


if __name__=="__main__":
    archive = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/"Downloads/HAR_Mixture_Audit_addce464.zip"
    parts,support = inputs(archive)
    t = scenarios(parts)
    verify(t)
    support.to_csv(OUT/"support.csv",index=False)
    t.to_csv(OUT/"scenarios.csv",index=False,float_format="%.9f")
    bounds = extremes(t)
    bounds.to_csv(OUT/"extremes.csv",index=False,float_format="%.9f")
    print(support.to_string(index=False))
    print(bounds[bounds.measure.str.startswith("P6")].round(3).to_string(index=False))
    # Sparse person-action cells can dominate when reweighted to 80%.
    restricted = {d:cm[:,:,:,cm[0,0,0].sum(-1).min(-1)>=20] for d,cm in parts.items()}
    print("At least 20 windows per class", {d:x.shape[3]//(2 if d=="HARTH" else 1)
                                           for d,x in restricted.items()})
    sensitivity = scenarios(restricted)
    sensitivity.to_csv(OUT/"min20.csv",index=False,float_format="%.9f")
    print(extremes(sensitivity).query("metric=='person'").round(3).to_string(index=False))
