"""Within-run paired changes only. Resample people and the same six paired seed indices."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def switches(ds, scores):
    """Paired window counts. One row per person, seed and scoring view."""
    archive = HERE.parent/"motion_kd/capacity/results"
    if ds == "MOT":
        d = pd.read_csv(HERE.parent/"base_ce/compact/results/MOT/index.csv.gz")
        last = d.groupby(["person", "y", "trial"]).score.transform("any")
        d["view"] = np.select([d.score, ~last], ["index", "other"], default="excluded")
    else:
        archive /= "WISDM"
        d = pd.read_csv(archive/"index.csv.gz").assign(view="external")
    fields = ["view", "person", "seed"]
    acc = scores[scores.view != "train"].pivot(index=fields, columns="arm", values="acc")
    rows = []
    with np.load(HERE/f"{ds}_predictions.npz") as saved:
        for h, test in d.groupby("fold"):
            test = test.reset_index(drop=True)
            for seed in scores.seed.unique():
                tag = f"fold{h}_{seed}"
                with np.load(archive/tag/"predictions.npz") as old:
                    e = old["common_base_E50"] == test.y.to_numpy()
                q = saved[tag+"_Q50"] == test.y.to_numpy()
                for (view, person), group in test[test.view != "excluded"].groupby(["view", "person"]):
                    i = group.index
                    rows.append((view, person, seed, len(i), (~e[i] & q[i]).sum(), (e[i] & ~q[i]).sum()))
    changes = pd.DataFrame(rows, columns=fields+["n", "corrected", "introduced"]).set_index(fields).sort_index()
    np.testing.assert_allclose(100*(changes.corrected-changes.introduced)/changes.n, acc.Q50-acc.E50, atol=1e-10)
    return changes


def compare(source, scores):
    rng = np.random.default_rng(71301221)

    def draws(n):
        return rng.multinomial(n, np.full(n, 1/n), size=25000)/n

    seeds = draws(6)
    rows, cross = [], {}
    for view in ["other", "external", "index"]:
        f = scores[scores.view == view].pivot(index=["fold","person","seed"], columns="arm", values="F1").sort_index()
        a = {name: f[name].to_numpy().reshape(-1, 6) for name in f}
        n = len(f)//6
        assert n == (48 if view == "external" else 24)
        assert f.groupby(level=["fold","person"]).size().eq(6).all()
        assert f.groupby(level="fold").size().eq(n*6//4).all() and np.isfinite(f).all().all()
        users = draws(n)
        pairs = "E50-H50 E50-CE C50-E50 C50-H50 G50-H50 U50-G50 U50-H50 E50-U50 P50-E50 P50-CE P50-H50"
        if view != "external":
            pairs += " R50-U50 E50-R50"
        if source == "local":
            pairs += " Q50-G50 E50-Q50 Q50-H50 Q50-CE Q50-U50"
        else:
            pairs += " E25-H25 U25-G25 E25-U25 E1-H1 U1-H1 E1-U1 E1-CE D1-CE LS10-CE"
        diffs = {}
        for pair in pairs.split():
            first, second = pair.split("-")
            diffs[pair] = a[first]-a[second]
        diffs["E-2U+H"] = diffs["E50-U50"]-diffs["U50-H50"]
        if source == "local":
            diffs["mean_between"] = (diffs["U50-G50"]+diffs["E50-Q50"])/2
            diffs["mean_within"] = (diffs["E50-U50"]+diffs["Q50-G50"])/2
            np.testing.assert_allclose(diffs["mean_within"]-diffs["mean_between"], diffs["Q50-U50"], atol=1e-12)
        for name, x in diffs.items():
            dist = (users@x*seeds).sum(1)
            person = x.mean(1)
            rows.append((source, view, name, x.mean(), *np.percentile(dist,[2.5,97.5]),
                         (person>1e-10).sum(), (person< -1e-10).sum(), n,
                         (x.reshape(4,-1).mean(1)>1e-10).sum(), (x.mean(0)>1e-10).sum()))
            if name in ("E-2U+H", "Q50-U50"):
                if view == "other":
                    cross[name] = (x.mean(), dist)
                if view == "external":
                    base, sample = cross[name]
                    rows.append((source, "external-other", name, x.mean()-base,
                                 *np.percentile(dist-sample,[2.5,97.5]), *[None]*5))
    return rows


if __name__ == "__main__":
    cloud = pd.read_csv(HERE/"cloud_f1.csv.gz")
    tables = {ds: pd.read_csv(HERE/f"{ds}_scores.csv.gz") for ds in ["MOT","WISDM"]}
    changes = pd.concat(switches(ds, df) for ds, df in tables.items())
    changes.to_csv(HERE/"switches.csv")
    print(changes.groupby("view").sum())
    local = pd.concat(tables.values())
    rows = compare("cloud", cloud)+compare("local", local)
    stats = pd.DataFrame(rows, columns="source view delta F1 low high improved declined n positive_folds positive_seeds".split())
    stats.to_csv(HERE/"paired.csv", index=False, float_format="%.8f")
    print(stats.query("view=='external-other'").iloc[:, :6].round(3).to_string(index=False))
