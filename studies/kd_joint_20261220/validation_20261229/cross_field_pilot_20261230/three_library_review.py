"""Secondary paired comparisons on the existing source pilot. Read-only, no outer logits."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
PILOT = HERE / "ipf"
RESULTS = PILOT / "results_24101_24102"
DS = ["AICOS", "MOT", "WISDM"]
SEEDS = [24101, 24102]


def effects(x):
    # Two paths 33 -> E33 -> 63 -> 66 and 33 -> 36 -> E36 -> 66.
    a3, a6 = x.R63-x.E33, x.Prior6-x.E36
    e3, e6 = x.E33-x.Prior3, x.E36-x.R36
    m3, m6 = x.R36-x.Prior3, x.Prior6-x.R63
    total = x.Prior6-x.Prior3
    for path in [e3+a3+m6, m3+e6+a6]:
        np.testing.assert_allclose(path, total, atol=1e-10)
    pairs = {f"{a}-{b}": x[a]-x[b] for a in ["R36","R63"]
             for b in ["Prior6","Prior3","LowKD10","LS10"]}
    return pd.DataFrame({**pairs, "R36-R63": x.R36-x.R63, "Prior6-Prior3": total,
                         "margin_3":m3, "margin_6":m6, "interaction":m6-m3,
                         "residual_3":a3, "residual_6":a6, "entropy_3":e3, "entropy_6":e6,
                         "residual":(a3+a6)/2, "entropy":(e3+e6)/2, "margin":(m3+m6)/2})


def summarize(x):
    # Average seeds first. Same resampled persons for all contrasts.
    people = x.groupby(level=["ds","person"]).mean()
    assert people.groupby(level="ds").size().to_dict() == dict(zip(DS, [16,18,36]))
    rng = np.random.default_rng(30122026)
    draws = np.zeros((12000, len(people.columns)))
    for ds in DS:
        a = people.loc[ds].to_numpy()
        ix = rng.integers(0, len(a), size=(len(draws), len(a)))
        draws += a[ix].mean(1)/len(DS)
    lo, hi = np.quantile(draws, [.025,.975], axis=0)
    folded = x.groupby(level=["ds","v"]).mean()
    by_ds = people.groupby(level="ds").mean()
    by_seed = x.groupby(level=["ds","seed"]).mean().groupby(level="seed").mean()
    return pd.concat([pd.DataFrame(dict(mean=by_ds.mean(),lo=lo,hi=hi,
                                         positive=(people>0).sum(),fold_positive=(folded>0).sum())),
                      by_seed.T,by_ds.T], axis=1)


def static_projection(z):
    # The final two native labels are sit and stand (either order), as in ipf/score_pilot.py.
    p, P, Q, F = (z[k] for k in ("pi","R33","R36","R66"))
    k = len(p)
    nz = ~np.eye(k,dtype=bool)
    np.testing.assert_allclose(p@Q, p@F, atol=1e-11, rtol=0)
    def kl(x,y):
        return ((p[:,None]*x)[nz]*np.log(x[nz]/y[nz])).sum()

    def project(pair):
        mask = np.isin(np.arange(k),pair)
        def tilt(t):
            x = P*np.exp(t*mask)
            return x/x.sum(1,keepdims=True)
        target = (p@F)[mask].sum()
        t = brentq(lambda b: (p@tilt(b))[mask].sum()-target, -32,32)
        S = tilt(t)
        assert abs((p@S)[mask].sum()-target)<1e-10
        for x in (Q,F):
            assert abs(kl(x,P)-kl(x,S)-kl(S,P))<1e-10
        return kl(S,P)

    pairs = list(combinations(range(k),2))
    projected = np.array([project(pair) for pair in pairs])
    static = projected[-1]
    assert pairs[-1] == (k-2,k-1)
    def flows(x):
        d = p[:,None]*(x-P)
        return 100*d[:-2,-2:].sum(), 100*d[-2:,-2:].sum()
    dyn,sta = flows(F)
    mixed_dyn, mixed_sta = flows(Q)
    return dict(shift=dyn+sta,full_dynamic=dyn,full_static=sta,
                mixed_dynamic=mixed_dyn,mixed_static=mixed_sta,
                share36=static/kl(Q,P),share66=static/kl(F,P),
                mean_pair36=projected.mean()/kl(Q,P),
                top_pair=int(static>=projected.max()-1e-12))


def inspect_designs():
    rows = []
    projections = []
    manifest = pd.read_csv(RESULTS/"manifest.csv")
    assert len(manifest)==24 and not manifest.duplicated(["ds","seed","v"]).any()
    for row in manifest.itertuples():
        src = PILOT / row.file
        assert ("MOT_native_layout" in src.parts) == (row.ds == "MOT")
        with np.load(src.parent.parent/"designs"/src.name) as z:
            projections.append(dict(ds=row.ds,**static_projection(z)))
            if row.ds not in DS:
                continue
            p = z["pi"]
            def h(k):
                x = z[k]
                return -(x*np.log(np.where(x>0, x, 1))).sum(1)
            for j in ["3","6"]:
                gap = h("R6"+j)-h("E3"+j)
                np.testing.assert_allclose(p@z["R6"+j],p@z["E3"+j],atol=1e-10,rtol=0)
                rows.append([row.ds, abs(p@gap), p@abs(gap), max(abs(gap))])
    t = pd.DataFrame(rows,columns=["ds","global_gap","mean_row_gap","max_row_gap"])
    assert len(t)==36 and t.global_gap.max()<2e-9
    print(t.groupby("ds").agg({"global_gap":"max","mean_row_gap":"mean","max_row_gap":"max"}))
    by_ds = pd.DataFrame(projections).groupby("ds")
    print(by_ds.mean().round(6).to_string())
    print(by_ds.agg({"shift":["min","max"],"share36":["min","max"],"top_pair":"sum"}))


if __name__ == "__main__":
    scores = pd.read_csv(RESULTS/"scores_person_seed.csv.gz")
    scores = scores[scores.ds.isin(DS)]
    assert sorted(scores.seed.unique())==SEEDS and sorted(scores.v.unique())==[1,2,3]
    assert scores.groupby(["ds","person"]).v.nunique().eq(1).all()
    assert scores.groupby(["ds","person"]).n.nunique().eq(1).all()
    assert scores.drop_duplicates(["ds","person"]).n.sum()==25933
    for metric in ["F1","NLL"]:
        x = scores.pivot(index=["ds","person","v","seed"],columns="arm",values=metric)
        assert x.shape==(140,8) and np.isfinite(x.to_numpy()).all()
        print(metric, x.groupby(level="ds").mean().mean().round(6).to_dict())
        print(summarize(effects(x)).round(5).to_string())
    inspect_designs()
    cloud = pd.read_csv(HERE.parent/"cloud_20261230/results/levels.csv")
    c = cloud.pivot(index=["arch","ds"],columns="loss",values="F1")
    print("Historical 600 steps only", c.R66-c.R63-c.R36+c.R33)
