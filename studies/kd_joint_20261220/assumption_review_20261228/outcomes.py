"""Read the paired sensor/weight controls at the historical common schedule."""
from behavior import HERE, OUT, INDEX, FAIR, manifest, LABELS, SEEDS, summarize, f1
import numpy as np
import pandas as pd

ARMS = ("Mass6", "Fixed6", "Mass3", "Fixed3")


def score():
    rows, logs = [], []
    for ds, txt in LABELS.items():
        labels = txt.split()
        with np.load(FAIR / "common" / f"{ds}.npz", allow_pickle=False) as old:
            for h, ev in manifest(ds).groupby("h"):
                stem = HERE / "controlled" / f"{ds}_{h}"
                g = pd.read_csv(stem.with_suffix(".csv"))
                assert (g.ds == ds).all() and (g.h == h).all() and tuple(g.seed) == SEEDS
                for key in ("t3", "t6", "tuned_mass", "tuned_signal"):
                    np.testing.assert_allclose(g[key + "_b"], 0.1 * (1 - 1 / len(labels)), atol=1e-8)
                logs.append(g)
                with np.load(stem.with_suffix(".npz"), allow_pickle=False) as bank:
                    assert len(bank.files) == len(SEEDS) * len(ARMS)
                    for seed in SEEDS:
                        np.testing.assert_array_equal(bank[f"{seed}_Mass6"], old[f"fold{h}_{seed}_Mass"])
                        for arm in ARMS:
                            z = bank[f"{seed}_{arm}"]
                            assert z.shape == (len(ev), len(labels)) and np.isfinite(z).all()
                            for person, ix in ev.groupby("person").indices.items():
                                v = f1(ev.y.to_numpy()[ix], z[ix], labels)
                                rows.append(dict(ds=ds, h=h, seed=seed, person=person, arm=arm, **v))
    raw = pd.concat(logs)
    scores = pd.DataFrame(rows).set_index(["arm", *INDEX]).sort_index()
    assert len(raw) == 96 and len(scores) == 112 * 6 * 4
    by = raw.drop(columns=["h", "seed"]).groupby("ds").mean()
    by.loc["All"] = by.mean()
    by.to_csv(OUT / "targets.csv")
    levels = scores.groupby(["arm", "ds"]).mean().reset_index()
    total = levels.drop(columns="ds").groupby("arm").mean().reset_index().assign(ds="All")
    pd.concat([levels, total]).to_csv(OUT / "controlled_levels.csv", index=False)
    # Compare every matched case to the archived scorer, before merging its references.
    prev = pd.read_csv(FAIR / "scores/common_people.csv.gz").set_index(["arm", *INDEX]).sort_index()
    cols = ["F1", "acc", "NLL"]
    here = scores.loc["Mass6", cols]
    np.testing.assert_allclose(here, prev.loc["Mass", cols].loc[here.index], rtol=0, atol=1e-7)
    effects = {
        a + "-" + b: scores.loc[a] - scores.loc[b]
        for a, b in [("Mass6", "Fixed6"), ("Mass3", "Fixed3"), ("Mass6", "Mass3"), ("Fixed6", "Fixed3")]
    }
    effects["interaction"] = effects["Mass6-Fixed6"] - effects["Mass3-Fixed3"]
    for arm in ARMS:
        for ref in ("CE", "LS10"):
            effects[arm + "-" + ref] = scores.loc[arm, cols] - prev.loc[ref, cols]
    tab = pd.concat([summarize(val).assign(pair=k) for k, val in effects.items()])
    tab.to_csv(OUT / "controlled_diffs.csv", index=False)
    tab[~tab.pair.str.endswith("-LS10")].to_csv(OUT / "controls.csv", index=False)
    print(
        tab.query("metric=='F1'")[["pair", "mean", "lo", "hi", "up", "down"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    score()
