"""Seed-1 check of training anchors, central panels and held-out chains.

Only the half-sample models are rebuilt. All centre predictions must match the
saved arrays. Compute F1 independently with sklearn, pooling paired halves first.
"""
from io import BytesIO
from zipfile import ZipFile

from panels import ARCHIVE, HERE, GROUPS
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from score import person_counts, symmetric_f1


def inputs(group, starts):
    # Direct release-row indexing, independently of reconstructed 512-point arrays.
    with ZipFile(ARCHIVE) as outer, ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
        def signal(name, axis):
            path = f"UCI HAR Dataset/{group}/Inertial Signals/{name}_{axis}_{group}.txt"
            with inner.open(path) as src:
                return np.loadtxt(src)
        arrays = [np.stack([signal(name, a) for a in "xyz"], axis=2)
                  for name in ("total_acc", "body_acc", "body_gyro")]
    def summarize(block):
        return np.column_stack([fn(block, axis=1) for fn in (np.mean, np.std, np.min, np.max)])
    acc = {(m, a): summarize(arrays[m][starts+a]) for m in (0, 1) for a in (1, 3, 5)}
    gyro = {(p, g): summarize(arrays[2][starts+g, p::2]) for p in (0, 1) for g in (1, 2, 4, 5)}
    return acc, gyro


def cached(group, part, starts):
    with np.load(HERE / f"{group}_{part}.npz") as data:
        np.testing.assert_array_equal(data["first_row"], starts)
        assert data["seeds"][0] == 1
        return data["pred"][..., 0, :, :].copy(), data["labels"][:, 0].copy(), data["train"]


def check(group, table, reference):
    starts = table.first_row.to_numpy()
    acc, gyro = inputs(group, starts)
    full, labels, _ = cached(group, "all", starts)
    halves = [cached(group, f"half{j}", starts) for j in (0, 1)]
    np.testing.assert_array_equal(halves[0][2], ~halves[1][2])
    for _, truth, train in halves:
        np.testing.assert_array_equal(truth, labels)
        assert set(table.chain[train]).isdisjoint(table.chain[~train])
    roles = ("fit", "seen_near", "seen_far", "unseen_near", "unseen_far", "all_near", "all_far")
    rows = []
    for li, label in enumerate(("real", "permuted")):
        y = labels[li]
        for m, mode in enumerate(("total", "body")):
            by_direction = []
            for ai, gi, phase in np.ndindex(2, 2, 2):
                a, g = (1, 5)[ai], (1, 5)[gi]
                near = 2 if g == 1 else 4
                anchors = np.column_stack((acc[m, a], gyro[phase, g]))
                central = np.concatenate([np.column_stack((acc[m, 3], gyro[1-phase, t]))
                                          for t in (near, 6-near)])
                # tree scale, role, panel
                out = np.full((2, 7, len(table)), -1, dtype=np.int8)
                out[:, 5:] = full[li, :, m, ai, gi, phase]
                for saved, _, train in halves:
                    forest = ExtraTreesClassifier(n_estimators=128, criterion="entropy", max_features="sqrt",
                                                  class_weight="balanced", random_state=1, n_jobs=1)
                    forest.fit(anchors[train], y[train])
                    features = np.vstack((anchors[train], central))
                    votes = np.zeros((len(features), 6))
                    for step, tree in enumerate(forest.estimators_, 1):
                        votes += tree.predict_proba(features)
                        if step not in (8, 128):
                            continue
                        scale = int(step == 128)
                        pred = forest.classes_[votes.argmax(axis=1)]
                        target = pred[train.sum():].reshape(2, -1)
                        np.testing.assert_array_equal(target, saved[li, scale, m, ai, gi, phase])
                        out[scale, 0, train] = pred[:train.sum()]
                        out[scale, 1:3][:, train] = target[:, train]
                        out[scale, 3:5][:, ~train] = target[:, ~train]
                assert out.min() >= 0
                by_direction.append([[100 * f1_score(y, role, labels=np.arange(6), average="macro",
                                                      zero_division=0) for role in options] for options in out])
            for ti, trees in enumerate((8, 128)):
                values = dict(zip(roles, np.mean(by_direction, axis=0)[ti]))
                for regime in ("all", "seen", "unseen"):
                    old = reference.loc[(group, trees, regime, label)]
                    for side in ("near", "far"):
                        np.testing.assert_allclose(values[regime+"_"+side], old[mode+"_"+side],
                                                   atol=1e-8, rtol=0)
                rows.append(dict(group=group, labels=label, trees=trees, mode=mode, seed=1, panels=len(table),
                                 directions=len(by_direction), half_predictions_matched=32*len(table),
                                 **values))
    return rows


def check_empty_classes():
    # Classes 3/4 appear only in predictions on one side, class 5 appears nowhere.
    y = np.array([[0, 0, 1, 2, 1], [1, 1, 0, 0, 0]])
    p = np.random.default_rng(910).integers(0, 3, size=(2, 2, 2, 2, 2, 2, 5))
    p[..., 0, 0], p[..., 1, 1] = 3, 4
    stats = person_counts(p, y, np.arange(5)).sum(axis=0)
    far = p[..., 1, :] == y
    a, b = symmetric_f1(p, y, stats, 2 * far[0] + far[1])
    direct = np.array([100 * f1_score(y[k], p[m, i, g, h, k, w], labels=np.arange(6),
                                      average="macro", zero_division=0)
                       for m, i, g, h, k, w in np.ndindex(p.shape[:-1])]).reshape(2, -1, 2)
    gains = (direct[..., 0] - direct[..., 1]).mean(axis=1)
    np.testing.assert_allclose((a+b).sum(), gains[0] - gains[1], atol=1e-10, rtol=0)
    print("Zero denominators in synthetic check:", (stats[..., 1, :] == 0).sum(), flush=True)


def main():
    check_empty_classes()
    source = pd.read_csv(HERE / "seeds.csv")
    reference = source[source.seed == 1].set_index(["group", "trees", "regime", "labels"])
    panels = pd.read_csv(HERE / "panels.csv")
    rows = []
    for group in GROUPS:
        rows.extend(check(group, panels[panels.group == group], reference))
        print(group, "checked all 64 seed-1 fits", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "anchor_audit.csv", index=False, float_format="%.9f")
    print(frame.round(3).to_string(index=False))
    print("Central predictions matched:", frame.half_predictions_matched.sum())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
