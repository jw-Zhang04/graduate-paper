"""Group-randomized training gyro side with paired complements; full groups only."""
import argparse
from copy import copy
from time import perf_counter

from panels import HERE, GROUPS, ARCHIVE, reconstruct
from fit import features, SEEDS
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits


def side_table(group, panels):
    assert len(panels) == 1081 and panels.group.drop_duplicates().tolist() == list(GROUPS)
    mask = np.random.default_rng(121208).integers(0, 2, size=(40, 1081), dtype=np.int8)
    return mask[:, panels.group.to_numpy() == group]


def run(group, starts):
    table, raw = reconstruct(ARCHIVE, group)
    frozen = pd.read_csv(HERE / "panels.csv")
    verified = frozen[frozen.group == group].reset_index(drop=True)
    pd.testing.assert_frame_equal(table, verified[table.columns], check_dtype=False)
    assert not verified.cross_panel_xyz.any()
    side = side_table(group, frozen)
    with np.load(HERE / f"{group}_all.npz") as saved:
        np.testing.assert_array_equal(saved["first_row"], table.first_row)
        np.testing.assert_array_equal(saved["seeds"], SEEDS)
        assert str(saved["sklearn"]) == sklearn.__version__
        labels = saved["labels"]
    acc = {(m, a): features(raw[key], a) for m, key in enumerate(("total_acc", "body_acc"))
           for a in (1, 3, 5)}
    gyro = {(g, p): features(raw["body_gyro"], g, p) for g in (1, 2, 4, 5) for p in (0, 1)}
    for start in starts:
        tick = perf_counter()
        batch = slice(start-1, start+19)
        # Label, trees, mode, acc side, complement, phase, seed, near/far, panel.
        out = np.full((2, 2, 2, 2, 2, 2, 20, 2, len(table)), -1, np.int8)
        for j, seed in enumerate(SEEDS[batch]):
            k = int(seed) - 1
            for flip, phase in np.ndindex(2, 2):
                right = (side[k] ^ flip).astype(bool)[:, None]
                anchor = np.where(right, gyro[5, phase], gyro[1, phase])
                near = np.where(right, gyro[4, 1-phase], gyro[2, 1-phase])
                far = np.where(right, gyro[2, 1-phase], gyro[4, 1-phase])
                for m, ai in np.ndindex(2, 2):
                    x = np.column_stack((acc[m, (1, 5)[ai]], anchor))
                    test = np.vstack([np.column_stack((acc[m, 3], value)) for value in (near, far)])
                    for li in (0, 1):
                        forest = ExtraTreesClassifier(n_estimators=128, criterion="entropy",
                                                      max_features="sqrt", class_weight="balanced",
                                                      random_state=int(seed), n_jobs=1)
                        forest.fit(x, labels[li, k])
                        prefix = copy(forest)
                        prefix.estimators_, prefix.n_estimators = forest.estimators_[:8], 8
                        for scale, model in enumerate((prefix, forest)):
                            out[li, scale, m, ai, flip, phase, j] = model.predict(test).reshape(2, -1)
            if j == 0 or (j + 1) % 5 == 0:
                print(group, "block", start, (j+1)*32, "/640 fits", round(perf_counter()-tick, 1), "s", flush=True)
        assert 0 <= out.min() <= out.max() < 6
        np.savez_compressed(HERE / f"mixed_{group}_{start:02d}.npz", pred=out, seeds=SEEDS[batch],
                            side=side[batch], labels=labels[:, batch], first_row=table.first_row,
                            sklearn=sklearn.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--starts", type=int, nargs="+", choices=(1, 21), default=(1, 21))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for group in GROUPS:
            run(group, args.starts)
