"""Compare recording support, without model fitting or evaluation."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from windows import OUT, RAW, recording

# Banos et al. (2014), Fig. 5a, LT row. Conditional on the manual's sensor order.
SELF_LT = [1, 2, 8, 10, 11, 14, 17]


def inspect(z, person, fold, mode):
    name = f"subject{person}_{mode}.log"
    # recording() requires a nonempty selection. Verify the two silent logs directly.
    if mode == "self" and person in (6, 13):
        r = pd.read_csv(z.open(name), sep="\t", header=None, usecols=[*range(93, 99), 119])
        assert r.loc[:, 93:98].eq(0).all().all() and r[119].between(0, 33).all()
        cells = [(person, fold, y, int((r[119] == y).sum()), 0, 0) for y in range(1, 34)]
        return [], [], cells, len(r), len(r)
    idx, x, cells, info = recording(z, name, person, fold)
    return idx, x, cells, info[3], info[5]


def location_check():
    # Two competing column orders. Compare hand claps and cycling on unwindowed data.
    rows = []
    with ZipFile(RAW) as z:
        for p in range(1, 18):
            for mode in ("ideal", "self"):
                r = pd.read_csv(z.open(f"subject{p}_{mode}.log"), sep="\t", header=None,
                                usecols=[5, 6, 7, 96, 97, 98, 119])
                for y in (21, 33):
                    x = r.loc[r[119].eq(y)].iloc[:, :6].to_numpy().reshape(-1, 2, 3)
                    x = x[np.isfinite(x).all((1, 2)) & (x != 0).any(axis=2).all(axis=1)]
                    if len(x):
                        rows.append((p, mode, y, len(x), *np.linalg.norm(x, axis=2).mean(0)))
    d = pd.DataFrame(rows, columns="person mode label rows block1 block8".split())
    d.to_csv(HERE / "location.csv", index=False)
    print(d.assign(first_larger=d.block1 > d.block8).groupby(["mode", "label"]).agg(
        records=("person", "size"), block1=("block1", "median"), block8=("block8", "median"),
        first_larger=("first_larger", "sum")))


def main():
    old = pd.read_csv(OUT / "index.csv")
    compact = pd.read_csv(HERE.parents[1] / "base_ce/compact/results/REALDISP/index.csv.gz")
    scored = compact[compact.score].sort_values("old_row")
    np.testing.assert_array_equal(scored.old_row, np.arange(len(old)))
    np.testing.assert_array_equal(scored[["person", "old_fold", "y", "start"]], old.iloc[:, :4])
    assert compact.groupby("person").fold.nunique().eq(1).all()
    folds = compact.groupby("person").fold.first()
    cells, stats, waves, idx, directions = [], [], [], [], {}
    with ZipFile(RAW) as z:
        for p, f in old.groupby("person").fold.first().items():
            for mode in ("ideal", "self"):
                ii, xx, cc, n, bad = inspect(z, p, f, mode)
                cells.extend((a, b, folds[p], y, mode, samples, eligible, selected)
                             for a, b, y, samples, eligible, selected in cc)
                stats.append((p, mode, n, bad))
                waves.extend(xx)
                for (_, _, y, _, _), wave in zip(ii, xx, strict=True):
                    if 19 <= y + 1 <= 25:
                        directions.setdefault((p, mode, y), []).append(wave[:, :3].mean(0))
                if mode == "ideal":
                    idx.extend(ii)
    pd.testing.assert_frame_equal(pd.DataFrame(idx, columns=old.columns), old)
    acc = np.stack(waves)[:, :, :3].reshape(len(waves), -1)
    assert len(np.unique(acc, axis=0)) == len(acc)
    keys = ["person", "fold6", "fold4", "label"]
    columns = ["samples", "eligible", "selected"]
    d = pd.DataFrame(cells, columns=keys + ["mode"] + columns).pivot(
        index=keys, columns="mode", values=columns)
    d.columns = [f"{mode}_{key}" for key, mode in d.columns]
    d = d.reset_index()
    assert len(d) == 17 * 33
    np.testing.assert_array_equal(d[["person", "fold6", "label"] + ["ideal_" + c for c in columns]],
                                  pd.read_csv(OUT / "coverage.csv"))
    d["matched"] = d[["ideal_selected", "self_selected"]].min(axis=1)
    paired = d[d.matched > 0]
    d.to_csv(HERE / "cells.csv", index=False)
    people = pd.DataFrame(stats, columns=["person", "mode", "rows", "invalid"]).pivot(
        index="person", columns="mode", values=["rows", "invalid"])
    people.columns = [f"{mode}_{key}" for key, mode in people.columns]
    people = people.join(d.groupby("person").agg(fold6=("fold6", "first"), fold4=("fold4", "first"),
        ideal_selected=("ideal_selected", "sum"), self_selected=("self_selected", "sum"),
        shared_labels=("matched", np.count_nonzero), per_side=("matched", "sum")))
    people["self_lt"] = people.index.isin(SELF_LT)
    angles = []
    for row in paired[paired.label.between(19, 25)].itertuples():
        a, b = [np.mean(directions[row.person, mode, row.label - 1], axis=0, dtype=float)
                for mode in ("ideal", "self")]
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))
        angles.append((row.person, angle))
    people["angle_deg"] = pd.DataFrame(angles, columns=["person", "angle"]).groupby("person").angle.median()
    people.to_csv(HERE / "people.csv")
    print(people.to_string(), d.matched.value_counts(), flush=True)
    print(people.groupby("self_lt").agg({"shared_labels": "sum", "per_side": "sum", "angle_deg": "median"}))
    for col in ("fold6", "fold4"):
        print(paired.groupby(col).agg(people=("person", "nunique"), labels=("label", "nunique"),
                                      cells=("matched", "size"), windows=("matched", "sum")))
        for h in d[col].unique():
            assert d.loc[(d[col] != h) & (d.ideal_selected > 0), "label"].nunique() == 33


if __name__ == "__main__":
    main()
    location_check()
