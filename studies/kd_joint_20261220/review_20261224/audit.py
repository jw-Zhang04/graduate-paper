"""Post hoc checks of the 24 Dec decisions. Only read the frozen test predictions."""
from itertools import groupby
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
X = HERE.parent / "mechanism_20261222/projection/boundary/matched/groups/crossed"
sys.path.insert(0, str(X / "rivals"))
from score_rivals import DATA, LABELS, M, P, SEEDS, cells, evaluation
from readouts import describe

ARMS = ("Residual", "Shrink", "P2", "LS10")
KEY = ["mode", "ds", "h", "person", "seed"]


def blocks(ds, mode):
    if mode == "new":
        for h, batch in groupby(cells(ds, False), lambda t: t[0].fold.iat[0]):
            rows = list(batch)
            assert [s for _, s, _ in rows] == list(SEEDS)
            w = rows[0][0]
            yield h, w, {a: np.stack([z[a] == w.y.values for _, _, z in rows]).astype(float)
                         for a in rows[0][2]}
        return
    w = evaluation(ds, mode != "old")
    with np.load(X / f"{mode}_{ds}.npz") as changed, np.load(X / f"{ds}.npz") as new, \
            np.load((P if mode == "old" else M) / f"{ds}.npz") as base:
        for h, t in w.groupby("fold"):
            bank = changed if f"fold{h}_{SEEDS[0]}_Residual" in changed else new
            assert mode == "bridge" or bank is changed
            refs = changed if mode == "bridge" and bank is changed else base
            z = {}
            for a in ARMS:
                src = bank if a in ARMS[:2] else refs
                z[a] = np.array([src[f"fold{h}_{seed}_{a}"].argmax(1) == t.y.values for seed in SEEDS], float)
            yield h, t, z


def stratify(ds, mode, h, w, z):
    r, s, p, l = [z[a] for a in ARMS]
    votes = l.sum(0) - l
    q = votes / 5
    d = r - s
    vals = dict(RS=d, RP=r-p, PS=p-s, RL=r-l, RS_disagree=abs(d),
                same_fix=d*(1-l), same_harm=-d*l, other_fix=d*(1-q), other_harm=-d*q)
    if mode == "new":
        # Average the correctness of independently trained rotations, never vote over them.
        for a in ARMS[:2]:
            rotated = [z[a+str(i)] for i in range(1, len(LABELS[ds].split())-1)]
            vals[a+"_original_minus_rotated"] = z[a] - np.mean(rotated, 0)
    for person, ix in w.groupby("person").indices.items():
        for group, mask in (("right", votes == 5), ("mixed", (votes > 0) & (votes < 5)), ("wrong", votes == 0)):
            use = mask[:, ix]
            measures = {name: 100*(use*v[:, ix]).mean(1) for name, v in vals.items()}
            for i, seed in enumerate(SEEDS):
                yield dict(mode=mode, ds=ds, h=h, person=person, seed=seed, group=group,
                           mass=100*use[i].mean(), **{a: val[i] for a, val in measures.items()})


def repeat(d):
    # Count ordered seed pairs with both signs nonzero, excluding the diagonal.
    pos, neg = (d > 0).sum(0), (d < 0).sum(0)
    n = pos + neg
    return [5*n, n*(n-1), pos*(pos-1)+neg*(neg-1)]


def routes(ds, h, w, z, steps, path, flips):
    with np.load(X / "route" / f"{ds}.npz") as bank, np.load(X / "timing" / f"{ds}.npz") as timing:
        def correct(a, step=1200, src=timing):
            return np.array([src[f"fold{h}_{s}_{a}_{step}"] == w.y.values for s in SEEDS], float)
        n = steps.loc[ds, h]
        np.testing.assert_array_equal(z["LS10"], correct("LS10", n))
        pairs = {a: z[a]-z["LS10"] for a in ("CE", "LS05", "P2", "Signal", "KD50")}
        pairs["early"] = correct("SS" if n <= 600 else "SM", n) - correct("MM", n)
        pairs["Residual-Shrink"] = z["Residual"] - z["Shrink"]
        for label, delta in pairs.items():
            counts = np.array(repeat(delta))
            for ix in w.groupby("person").indices.values():
                flips.append([ds, label, *counts[:, ix].mean(1)])
        l = correct("LS10")
        for suffix in ("", "s"):
            b, f = ((correct("MS"), correct("SS")) if suffix else
                    (correct("B", src=bank), correct("F", src=bank)))
            e, head = (correct(a+suffix, src=bank) for a in ("E", "H"))
            enc = (e-b+f-head)/2
            for name, d in (("encoder", enc), ("head", f-b-enc), ("total", f-b)):
                for tag, q in (("same", l), ("others", (l.sum(0)-l)/5)):
                    for ix in w.groupby("person").indices.values():
                        a = 100*d[:, ix]
                        path.append([ds, h, name, tag, (a*(1-q[:, ix])).mean(), (-a*q[:, ix]).mean(), a.mean()])


def pooled(df, keys, metrics):
    by = df.groupby(["ds", *keys])[metrics].mean().reset_index()
    overall = by.groupby(keys)[metrics].mean().reset_index().assign(ds="All")
    return pd.concat([by, overall], ignore_index=True)


def main():
    steps = pd.read_csv(M/"steps.csv").set_index(["ds","h"]).steps
    rows, path, flips = [], [], []
    for mode in ("old", "bridge", "new"):
        for ds in DATA:
            for h, w, z in blocks(ds, mode):
                rows.extend(stratify(ds, mode, h, w, z))
                if mode == "new":
                    routes(ds, h, w, z, steps, path, flips)
    t = pd.DataFrame(rows)
    assert len(t) == 3*112*6*3 and not t.duplicated(KEY+["group"]).any()
    np.testing.assert_allclose(t.RS, t.RP+t.PS, atol=1e-10)
    for tag in ("same", "other"):
        np.testing.assert_allclose(t.RS, t[tag+"_fix"]-t[tag+"_harm"], atol=1e-10)
    fields = list(t.columns[6:])
    total = t.groupby(KEY)[fields].sum(min_count=1).reset_index().assign(group="all")
    np.testing.assert_allclose(total.mass, 100)
    for mode, part in total.groupby("mode"):
        ref = pd.read_csv(X/f"{mode}_people.csv.gz").pivot(index=KEY[1:], columns="arm", values="acc")
        actual = part.set_index(KEY[1:]).sort_index()
        for key, a, b in (("RS","Residual","Shrink"), ("RP","Residual","P2"), ("RL","Residual","LS10")):
            np.testing.assert_allclose(actual[key], (ref[a]-ref[b]).reindex(actual.index), atol=1e-8)
    strata = pooled(pd.concat([t, total]), ["mode","group"], fields)
    strata.to_csv(HERE/"strata.csv", index=False, float_format="%.9f")
    stats = [describe(u, ["RS","RP","PS","RL"]).assign(group=g) for g,u in t[t["mode"]=="new"].groupby("group")]
    pd.concat(stats).to_csv(HERE/"strata_intervals.csv", index=False, float_format="%.9f")
    table = pd.DataFrame(path, columns="ds h arm anchor fix harm net".split())
    out = pooled(table, ["arm","anchor"], ["fix","harm","net"])
    folds = table.groupby(["ds","h","arm","anchor"]).fix.mean().gt(1e-9).reset_index()
    pos = folds.groupby(["arm","anchor"]).fix.sum()
    out = out.merge(pos.rename("positive_folds"), on=["arm","anchor"])
    out.loc[out.ds!="All","positive_folds"] = np.nan
    for _, a in out.groupby(["ds","arm"]):
        np.testing.assert_allclose(a.net, a.net.iloc[0], atol=1e-10)
    out.to_csv(HERE/"routes.csv", index=False, float_format="%.9f")
    f = pd.DataFrame(flips, columns="ds pair initial both same".split())
    c = pooled(f, ["pair"], ["initial","both","same"])
    c["repeat_pct"] = 100*c.both/c.initial
    c["direction_pct"] = 100*c.same/c.both
    c[["ds","pair","repeat_pct","direction_pct"]].to_csv(HERE/"repeat.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
