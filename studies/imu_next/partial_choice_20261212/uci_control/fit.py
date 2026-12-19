"""Single-process fits on measured UCI HAR signals. Run panels.py first."""
from copy import copy
from time import perf_counter
import argparse

from panels import ARCHIVE, GROUPS, HERE, reconstruct  # sets thread limits before NumPy
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

SEEDS = np.arange(1, 41)
PARTS = ("all", "half0", "half1")


def assignments(table, group_id):
    rng = np.random.default_rng([20261212, 0, group_id])
    half = np.full(len(table), -1, dtype=np.int8)
    for _, rows in table.groupby(["subject", "label"], sort=True):
        sizes = rows.groupby("chain").size().to_dict()
        assert len(sizes) >= 2
        totals = [0, 0]
        for chain in sorted(rng.permutation(list(sizes)), key=lambda c: -sizes[c]):
            side = int(rng.integers(2)) if totals[0] == totals[1] else int(totals[1] < totals[0])
            half[rows.index[rows.chain == chain]] = side
            totals[side] += sizes[chain]
        assert min(totals) > 0
    assert table.assign(half=half).groupby("chain").half.nunique().max() == 1
    y = table.label.to_numpy()
    labels = np.broadcast_to(y, (2, len(SEEDS), len(table))).copy()
    for j, seed in enumerate(SEEDS):
        for h in (0, 1):
            use = half == h
            rng = np.random.default_rng([20261212, 1, group_id, int(seed), h])
            labels[1, j, use] = rng.permutation(y[use])
            np.testing.assert_array_equal(np.bincount(labels[1, j, use]), np.bincount(y[use]))
    return half, labels


def features(raw, window, phase=None):
    values = raw[:, 64*window:64*window+128]
    if phase is not None:
        values = values[:, phase::2]
    return np.concatenate([fn(values, axis=1) for fn in (np.mean, np.std, np.min, np.max)], axis=-1)


def fit(group, parts):
    table, raw = reconstruct(ARCHIVE, group)
    verified = pd.read_csv(HERE / "panels.csv")
    verified = verified[verified.group == group].reset_index(drop=True)
    pd.testing.assert_frame_equal(table, verified[table.columns], check_dtype=False)
    assert not verified.cross_panel_xyz.any()
    half, labels = assignments(table, GROUPS.index(group))
    print(group, "halves", np.bincount(half), "sklearn", sklearn.__version__, flush=True)
    acc = {(m, a): features(raw[key], a) for m, key in enumerate(("total_acc", "body_acc"))
           for a in (1, 3, 5)}
    gyro = {(g, p): features(raw["body_gyro"], g, p) for g in (1, 2, 4, 5) for p in (0, 1)}
    for part in parts:
        start = perf_counter()
        train = np.ones(len(half), bool) if part == "all" else half == int(part[-1])
        # Label regime, trees, acceleration mode, acceleration side, gyro side,
        # training parity, seed, test gyro (near / far), panel.
        pred = np.full((2, 2, 2, 2, 2, 2, len(SEEDS), 2, len(table)), -1, dtype=np.int8)
        for count, (m, ai, gi, phase) in enumerate(np.ndindex(2, 2, 2, 2), 1):
            a, g = (1, 5)[ai], (1, 5)[gi]
            near, far = ((2, 4), (4, 2))[gi]
            x = np.column_stack((acc[m, a], gyro[g, phase]))[train]
            xt = np.vstack([np.column_stack((acc[m, 3], gyro[t, phase ^ 1])) for t in (near, far)])
            for k, seed in enumerate(SEEDS):
                for label_mode in (0, 1):
                    forest = ExtraTreesClassifier(n_estimators=128, criterion="entropy",
                                                  class_weight="balanced", max_features="sqrt",
                                                  random_state=int(seed), n_jobs=1)
                    forest.fit(x, labels[label_mode, k, train])
                    small = copy(forest)
                    small.estimators_ = forest.estimators_[:8]
                    small.n_estimators = 8
                    for scale, model in enumerate((small, forest)):
                        pred[label_mode, scale, m, ai, gi, phase, k] = model.predict(xt).reshape(2, -1)
            if count == 1 or count % 4 == 0:
                print(group, part, count*80, "/1280 fits", round(perf_counter()-start, 1), "s", flush=True)
        assert pred.min() >= 0 and pred.max() < 6
        np.savez_compressed(HERE / f"{group}_{part}.npz", pred=pred, seeds=SEEDS, labels=labels,
                            half=half, train=train, subject=table.subject, first_row=table.first_row,
                            sklearn=sklearn.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for group in args.groups:
            fit(group, args.parts)
