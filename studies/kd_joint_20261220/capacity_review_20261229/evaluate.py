"""Score all paired checkpoints together, with no validation or model selection."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assumption_review_20261228"))
from behavior import FAIR, LABELS, INDEX, SEEDS, manifest, f1

WIDTHS = ("small", "base", "wide")
ARMS = ("CE", "LS10", "Mass", "Prior", "SFixed")
PAIRS = [("SFixed", "Prior"), ("Prior", "LS10"), ("SFixed", "LS10"), ("Mass", "LS10")]
AUDIT = [("LS10", "CE"), ("Prior", "CE"), ("SFixed", "CE")]
METRICS = ["F1", "NLL", "top2"]


def read():
    steps = pd.read_csv(FAIR.parents[1] / "mechanism_20261222/projection/boundary/matched/steps.csv")
    reference = set(steps.loc[steps.steps == 600, ["ds", "h"]].itertuples(index=False, name=None))
    rows = []
    for ds, names in LABELS.items():
        with np.load(FAIR / "common" / f"{ds}.npz") as old:
            for h, ev in manifest(ds).groupby("h"):
                for seed in SEEDS[:2]:
                    with np.load(HERE / "predictions" / f"{ds}_{h}_{seed}.npz") as data:
                        np.testing.assert_array_equal(ev.person, data["person"])
                        np.testing.assert_array_equal(ev.y, data["y"])
                        if (ds, h) in reference:
                            np.testing.assert_array_equal(data["base_Mass"], old[f"fold{h}_{seed}_Mass"])
                        for width in WIDTHS:
                            for arm in ARMS:
                                z = data[width + "_" + ("Hard" if arm == "CE" else arm)]
                                assert z.shape == (len(ev), len(names.split())) and np.isfinite(z).all()
                                for person, ix in ev.groupby("person").indices.items():
                                    m = f1(ev.y.to_numpy()[ix], z[ix], names.split())
                                    rows.append(dict(ds=ds, h=h, seed=seed, person=person, width=width, arm=arm, **m))
    t = pd.DataFrame(rows).set_index(["width", "arm", *INDEX])[METRICS].sort_index()
    assert len(t) == 112*2*3*5 and t.index.is_unique and t.notna().all().all()
    print(len(reference)*2, "reference Mass replays matched exactly")
    return t


def report(t):
    people = t.groupby(["width", "arm", "ds", "person"]).mean()
    change = people.F1 - people.xs("CE", level="arm").F1
    people["below_CE"] = (change < -1e-9).astype(int)
    people["gap"] = (-change).clip(lower=0)
    levels = people.groupby(["width", "arm", "ds"]).agg(
        F1=("F1","mean"), NLL=("NLL","mean"), top2=("top2","mean"), n=("F1","size"),
        below_CE=("below_CE","sum"), gap=("gap","mean"))
    overall = levels.groupby(["width", "arm"]).agg(
        dict(F1="mean", NLL="mean", top2="mean", n="sum", below_CE="sum", gap="mean"))
    overall["ds"] = "All"
    pd.concat([levels, overall.set_index("ds", append=True)]).to_csv(HERE / "levels.csv", float_format="%.6f")

    contrasts = {}
    for a, b in PAIRS + AUDIT:
        delta = t.xs(a, level="arm") - t.xs(b, level="arm")
        for w in WIDTHS:
            contrasts[a+"-"+b, w] = delta.loc[w]
        contrasts[a+"-"+b, "wide-small"] = delta.loc["wide"] - delta.loc["small"]
        # Post hoc contrast on equally spaced log2 channel widths.
        contrasts[a+"-"+b, "middle-vs-ends"] = delta.loc["base"] - (delta.loc["small"] + delta.loc["wide"])/2
    x = pd.concat(contrasts, axis=1)
    assert x.notna().all().all() and x.groupby(INDEX[:3]).size().eq(2).all()
    np.testing.assert_allclose(x["SFixed-LS10"], x["SFixed-Prior"]+x["Prior-LS10"], atol=1e-12)
    np.testing.assert_allclose(x["Prior-CE"], x["Prior-LS10"]+x["LS10-CE"], atol=1e-12)
    by = x.groupby("ds").mean()
    draws = []
    for ds, g in x.groupby("ds"):
        rng = np.random.default_rng([20261224, 22, list(LABELS).index(ds)])
        f = rng.multinomial(4, [.25]*4, size=12000) * g.groupby("h").size().to_numpy()
        s = rng.multinomial(2, [.5]*2, size=12000)
        weights = ((f/f.sum(1, keepdims=True))[:, :, None] * (s/2)[:, None, :]).reshape(-1, 8)
        draws.append(weights @ g.groupby(["h","seed"]).mean().to_numpy())
    boot = np.mean(draws, axis=0)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    folds = x.groupby(["ds", "h"]).mean()
    assert len(folds) == 16
    seeds = x.groupby(["ds","seed"]).mean().groupby("seed").mean().T
    out = by.T.assign(mean=by.mean(), lo=lo, hi=hi, boot_se=boot.std(0, ddof=1),
                      folds_up=(folds > 1e-9).sum(), folds_down=(folds < -1e-9).sum()).join(seeds)
    out.index.names = ["contrast", "width", "metric"]
    out.to_csv(HERE / "contrasts.csv", float_format="%.6f")
    print(overall.round(4))
    print(out.xs("F1", level="metric").round(3).to_string())


if __name__ == "__main__":
    report(read())
