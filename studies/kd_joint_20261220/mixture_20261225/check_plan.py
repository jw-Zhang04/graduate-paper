"""Check the proposed five-class mixture using only person/window indices, no logits."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ROOT / "mechanism_20261222/projection/boundary/matched/folds.csv"
# Common order: walk, run, sit, stand, stairs.
LABELS = {"KU": [4, 4, 0, 1, 3, 2], "MOT": [4, 4, 0, 1, 3, 2],
          "WISDM": [0, 1, 4, 2, 3], "AICOS": [0, 1, 4, 4, 2, 3]}


def read(name):
    plan = pd.read_csv(FOLDS)
    rows = []
    for ds, labels in LABELS.items():
        p = (ROOT / "independent_20261222/results" / (name + ".csv") if ds == "AICOS"
             else ROOT / "selection/results" / ds / (name + ".csv.gz"))
        t = pd.read_csv(p, usecols=["person", "y"])
        fold = plan.loc[plan.ds == ds].set_index("person").fold
        assert set(t.person) == set(fold.index)
        t["action"] = t.y.map(dict(enumerate(labels)))
        assert t.action.notna().all() and t.groupby("person").action.nunique().eq(5).all()
        rows.append(t.assign(ds=ds, h=t.person.map(fold)))
    return pd.concat(rows, ignore_index=True)


def cases():
    q = pd.DataFrame(.05, index=list(LABELS), columns=range(5))
    yield "equal", q
    large = q * (4 / 15)
    large.loc["WISDM"] = .16
    yield "WISDM80", large
    walk = q / 4
    walk[0] = .2
    yield "walk80", walk
    change = q * 0
    change.loc[["KU", "MOT"], [0, 4]] = [[.03, -.03], [-.03, .03]]
    assert change.sum().eq(0).all() and change.sum(axis=1).eq(0).all()
    yield "interaction+", q + change
    yield "interaction-", q - change


def main():
    train, test = read("train"), read("evaluation")
    assert (len(train), len(test)) == (41423, 38267)
    print(pd.crosstab(train.ds, train.action))
    for h in range(4):
        t, e = train[train.h != h], test[test.h == h]
        ids = set(zip(t.ds, t.person))
        out = set(zip(e.ds, e.person))
        assert ids.isdisjoint(out) and len(ids | out) == 112
        cells = t.groupby(["ds", "action"])
        people = cells.person.transform("nunique")
        windows = t.groupby(["ds", "person", "action"]).y.transform("size")
        steps = (len(t) + 63) // 64
        print(f"Fold {h}: {len(ids)}+{len(out)} people, {len(t)}+{len(e)} windows, {steps * 3} steps")
        for name, target in cases():
            mass = target.stack().reindex(pd.MultiIndex.from_frame(t[["ds", "action"]])).to_numpy()
            weight = mass / people / windows
            actual = weight.groupby([t.ds, t.action]).sum().unstack().loc[target.index]
            assert weight.gt(0).all() and np.isclose(weight.sum(), 1)
            np.testing.assert_allclose(actual, target, atol=1e-12, rtol=0)
            print(name, "max single-window coefficient", round(steps * weight.max(), 4))


if __name__ == "__main__":
    main()
