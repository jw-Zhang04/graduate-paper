"""Post hoc checks on paired predictions, without fitting new students."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from score_supplement import HERE, RAW, FOLDS

KEY = ["ds", "steps", "width"]
PAIR = KEY + ["person", "seed", "a", "b"]


def metrics(p, y):
    loss = -np.log(p[np.arange(len(y)), y])
    confidence = p.max(1)
    correct = p.argmax(1) == y
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=confidence-correct)).sum()/len(y)
    brier = ((p-np.eye(p.shape[1])[y])**2).sum(1)
    return loss.mean(), ece, brier.mean(), np.maximum(loss-np.log(10), 0).mean()


def rescore(path):
    ds, ab, seed = path.stem.split("_")
    a, b = map(int, ab)
    folds = FOLDS.query("ds==@ds").set_index("person").fold
    with np.load(path) as bank:
        y, people, v = (bank["val_"+k] for k in ("y", "person", "fold"))
        np.testing.assert_array_equal(v, folds.loc[people])
        assert set(v) == set(range(4))-{a,b}
        for tag in bank.files:
            if not tag.endswith("_p4"):
                continue
            steps, width, arm, _ = tag.split("_")
            if arm not in ("LS10","Mass"):
                continue
            p = bank[tag][len(bank["train_person"]):]
            logp = np.log(p)
            for testfold in np.unique(v):
                # Both folds were absent from this model's training. Swap their roles.
                fit = v != testfold
                _, inv, counts = np.unique(people[fit], return_inverse=True, return_counts=True)
                weight = 1/counts[inv]
                u, label = logp[fit], y[fit]
                def nll(log_t):
                    l = log_softmax(u/np.exp(log_t),axis=1)
                    return np.average(-l[np.arange(len(label)),label], weights=weight)
                opt = minimize_scalar(nll, bounds=(-4,4), method="bounded")
                assert opt.success and opt.fun <= nll(0)+1e-8 and abs(opt.x)<3.999
                temp = np.exp(opt.x)
                scaled = np.exp(log_softmax(logp/temp,axis=1))
                np.testing.assert_array_equal(scaled.argmax(1),p.argmax(1))
                for person in np.unique(people[~fit]):
                    i = people == person
                    assert not (fit & i).any()
                    yield (ds,int(steps),float(width),person,int(seed),a,b,arm,temp,
                           *metrics(p[i],y[i]),*metrics(scaled[i],y[i]))


def report():
    files = sorted(RAW.glob("*_??_24???.npz"))
    assert len(files)==24
    measures = ["NLL","ECE","Brier","excess"]
    rows = pd.DataFrame((row for f in files for row in rescore(f)),
                        columns=PAIR+["arm","T"]+measures+["scaled_"+x for x in measures])
    old = pd.read_csv(RAW/"people.csv.gz").query("quarter==4 and split=='val'")
    index = PAIR+["arm"]
    t = rows.set_index(index).sort_index()
    raw = old[old.arm!="CE"].set_index(index).sort_index()
    assert raw.index.equals(t.index) and t.index.is_unique and t.groupby(KEY+["person","arm"]).size().eq(6).all()
    np.testing.assert_allclose(t[["NLL","Brier"]],raw[["NLL","Brier"]],atol=1e-10,rtol=0)
    t["F1"] = raw.F1
    delta = t.xs("Mass",level="arm")-t.xs("LS10",level="arm")
    per = delta.groupby(KEY+["person"]).mean()
    per.to_csv(RAW/"paired_diagnostics.csv",float_format="%.9f")
    by = per.groupby(KEY)
    out = by.mean().drop(columns="T")
    out["n"] = by.size()
    for m in ("NLL","Brier","scaled_NLL"):
        out[m+"_lower"] = (per[m]<0).groupby(KEY).sum()
    out["F1_median"] = by.F1.median()
    omitted = (by.F1.transform("sum")-per.F1)/(by.F1.transform("size")-1)
    out["F1_omit_min"] = omitted.groupby(KEY).min()
    out["F1_omit_max"] = omitted.groupby(KEY).max()
    # Rank difficulty using CE from the other seed, never either term of the comparison.
    ce = old[old.arm=="CE"].groupby(KEY+["person","seed"]).NLL.mean().unstack()
    effects = delta.groupby(KEY+["person","seed"]).NLL.mean().unstack()
    assert ce.index.equals(effects.index) and list(ce.columns)==list(effects.columns)==[24101,24102]
    for rank,score in ((24101,24102),(24102,24101)):
        hard = ce[rank]>ce[rank].groupby(KEY).transform("median")
        assert hard.groupby(KEY).mean().eq(.5).all()
        out[f"hard_minus_easy_{score}"] = (effects.loc[hard,score].groupby(KEY).mean()
                                             - effects.loc[~hard,score].groupby(KEY).mean())
    out.to_csv(HERE/"diagnostics.csv",float_format="%.6f")

    seed = delta.groupby(KEY+["seed"]).F1.mean().unstack("width")
    seed.columns = ["small","base","wide"]
    seed["mid_minus_ends"] = seed.base-(seed.small+seed.wide)/2
    seed.to_csv(HERE/"by_seed.csv",float_format="%.6f")
    print(out.round(5).to_string())
    print(seed.round(3))


if __name__=="__main__":
    report()
