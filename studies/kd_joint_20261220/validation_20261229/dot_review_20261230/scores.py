"""Check existing HAR scores, without retraining or modifying the source tables."""
from pathlib import Path
import numpy as np
import pandas as pd

V = Path(__file__).resolve().parent.parent
DOT = V.parents[2] / "archives/HAR_20261230/dot"
S = V / "s_fixed_optimization_20261230/results_full"
LIB = ["AICOS", "MOT", "WISDM"]


def f1(m):
    return 200 * np.diag(m) / (m.sum(0) + m.sum(1))


def nll(z, y, T=1):
    z = z.astype(float) / T
    return np.logaddexp.reduce(z, axis=1) - z[np.arange(len(y)), y]


def equal(t):
    return t.groupby("ds").mean().loc[LIB].mean()


r = pd.read_csv(V / "results/performance/scores_person_seed.csv.gz")
r = r[r.ds.isin(LIB)].set_index(["ds", "fold", "seed", "width", "arm", "person"]).sort_index()
T = (
    pd.read_csv(V / "runs/analysis/performance_review/source_temperatures.csv")
    .set_index(["ds", "h", "width", "arm"])
    .T.loc["T"]
)
out = []
prior = {}
for (ds, h, s, w), g in r.groupby(level=[0, 1, 2, 3]):
    with np.load(V / f"runs/performance/outer/{ds}_{h}_{s}_w{w}.npz") as z:
        y, p = z["y"], z["person"]
        assert len(y) == g.windows.sum() / 11
        for arm in g.index.get_level_values("arm").unique():
            a = z[arm]
            k = a.shape[1]
            raw = nll(a, y)
            cal = nll(a, y, T[ds, h, w, arm])
            for person in np.unique(p):
                mask = p == person
                mat = np.bincount(k * y[mask].astype(int) + a[mask].argmax(1), minlength=k * k).reshape(
                    k, k
                )
                if w == 1 and arm in ("Prior6", "Prior3"):
                    prior[ds, person, s, arm] = f1(mat).mean()
                ref = g.loc[(ds, h, s, w, arm, person)]
                np.testing.assert_allclose(
                    [f1(mat).mean(), raw[mask].mean(), cal[mask].mean()],
                    ref[["F1", "NLL", "NLL_T"]].astype(float),
                    rtol=0,
                    atol=2e-6,
                )
        if w == 2:
            a, b, c = [z[v] for v in ["SFixed6", "SFixed3", "Prior3"]]
            ta, tb, tc = [T[ds, h, w, v] for v in ["SFixed6", "SFixed3", "Prior3"]]
            d = nll(a, y, ta) - nll(c, y, tc)
            ca, cc = a.argmax(1) == y, c.argmax(1) == y
            t = pd.DataFrame(
                dict(
                    ds=ds,
                    person=p,
                    corrected=d * (ca & ~cc),
                    damaged=d * (~ca & cc),
                    both_ok=d * (ca & cc),
                    both_wrong=d * (~ca & ~cc),
                    wrong_switch=d * (~ca & ~cc & (a.argmax(1) != c.argmax(1))),
                    raw=nll(a, y) - nll(b, y),
                    T3=nll(a, y, tb) - nll(b, y, tb),
                    T6=nll(a, y, ta) - nll(b, y, ta),
                    own=nll(a, y, ta) - nll(b, y, tb),
                )
            )
            out.append(t.groupby(["ds", "person"]).mean())
print("Main table rows checked", len(r))
print(
    r.groupby(["ds", "width", "arm"])[["F1", "NLL_T"]]
    .mean()
    .groupby(["width", "arm"])
    .mean()
    .unstack(0)
    .round(5)
)
print("NLL cells and temperature cross-check", equal(pd.concat(out)).round(7))
for w, arm in [(1, "Prior6"), (2, "SFixed6")]:
    scores = r.xs(w, level="width").groupby(["ds", "person", "arm"])[["F1", "NLL_T"]].mean()
    d = scores.xs(arm, level="arm") - scores.xs("Prior3", level="arm")
    print(arm, len(d), (d.F1 > 0).sum(), (d.NLL_T < 0).sum(), ((d.NLL_T < 0) & (d.F1 < 0)).sum(), equal(d))

prior = pd.Series(prior)
prior.index.names = ["ds", "person", "seed", "arm"]
old = prior.groupby(["ds", "person", "arm"]).mean().unstack()
sensitivity = {}
for ds in LIB:
    for h in range(4):
        with np.load(V / f"runs/seed2027/outer/{ds}_{h}_2027_w1.npz") as z:
            for person in np.unique(z["person"]):
                ix = z["person"] == person
                y = z["y"][ix].astype(int)
                p = []
                for arm in ["Prior6", "Prior3"]:
                    a = z[arm][ix]
                    k = a.shape[1]
                    p.append(f1(np.bincount(k * y + a.argmax(1), minlength=k * k).reshape(k, k)).mean())
                sensitivity[ds, person] = p[0] - p[1]
s = pd.Series(sensitivity).reindex(old.index)
assert len(s) == 94 and s.notna().all()
d = old.Prior6 - old.Prior3
print("2027 mean", equal(s), "reversals by tolerance")
for tol in (0, 1e-8, 1e-7):
    keep = (s.abs() > tol) & (d.abs() > tol)
    print(tol, ((d * s < 0) & keep).sum(), "ties", (~keep).sum())

# The local second-round export retains confusion matrices but no logits.
keys = ["ds", "lane", "seed", "person", "windows", "arm"]
b = pd.read_csv(S / "absolute_person_seed.csv").set_index(keys)
c = pd.read_csv(S / "confusion_person_seed.csv")
rows = {}
for ix, g in c.groupby(keys):
    m = g.pivot(index="true", columns="pred", values="count").to_numpy()
    assert m.sum() == ix[4]
    vals = f1(m)
    rows[ix] = [vals.mean(), vals[int(ix[0] == "MOT") * 2]]
b2 = pd.DataFrame.from_dict(rows, orient="index", columns=["F1", "walk"])
b2.index = pd.MultiIndex.from_tuples(b2.index, names=keys)
assert len(b2) == 560 and b.index.is_unique and set(b.index) == set(b2.index)
np.testing.assert_allclose(b.F1_pp, b2.loc[b.index].F1, atol=1e-8, rtol=0)
t = b2.join(b[["NLL", "Brier"]]).groupby(["ds", "person", "arm"]).mean()
print("second round", len(b2), t.groupby(["ds", "arm"]).mean().groupby("arm").mean())
print("walk", (t.xs("Qhalf", level="arm") - t.xs("S6", level="arm")).groupby("ds").mean())
cells = pd.read_csv(S / "four_cells_person_seed.csv")
ns = b.NLL.unstack("arm")
for pair, g in cells.groupby("pair"):
    u, v = pair.split("-")
    n = g.groupby(keys[:-1]).signed_NLL.sum()
    assert len(n) == len(ns)
    np.testing.assert_allclose(n, (ns[u] - ns[v]).loc[n.index], atol=1e-8)
old = pd.concat(
    [
        pd.read_csv(next(DOT.glob(k + "*/results_three_lanes/absolute_person_seed.csv")))
        for k in ("07", "17")
    ]
)
old = old.groupby(["ds", "person", "arm"]).macroF1_pp.mean().unstack()
new = t.F1.unstack()
diff = pd.DataFrame({"old": (old.S6 - old.M6).loc[new.index], "new": new.S6 - new.M6})
assert len(diff) == 70 and not diff.isna().any().any()
sign = np.sign(diff.where(diff.abs() > 1e-8, 0)).prod(axis=1)
print("old,new", equal(diff), diff.corr(), sign.value_counts())
