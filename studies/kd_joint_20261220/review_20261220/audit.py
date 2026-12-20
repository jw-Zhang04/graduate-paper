"""Rebuild exploratory IMU diagnostics from the saved predictions, without training."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2] / "archives/KD_Joint_Experiments_20261220.zip"
SETS = {"USC": (14, 660), "MHE": (10, 1200), "MOT": (24, 1440), "UCI": (21, 1260)}
SEEDS = [9101, 9102, 9103]


def class_mean(q, y):
    return pd.DataFrame(q).groupby(y).transform("mean").to_numpy()


def training(d, teacher):
    members = cross_person = cross_fold = 0
    tv = 0.
    for h, q in enumerate(teacher):
        train = d[(d.fold != h) & (d.held == 0)]
        y, person, fold = train[["y", "person", "fold"]].to_numpy().T
        e = q[train.index]
        shared = class_mean(e, y)
        i = np.arange(len(y))
        p = shared[i, y]
        rd = e.copy()
        rd[i, y] = 0
        rd *= ((1 - p) / rd.sum(axis=1))[:, None]
        rd[i, y] = p
        np.testing.assert_allclose(rd.sum(axis=1), 1, atol=1e-12, rtol=0)
        tv += np.abs(class_mean(rd, y) - shared).sum() / 2
        members += len(y)
        for seed in SEEDS:
            rng = np.random.default_rng([184, h, seed])
            donor = i.copy()
            for label in np.unique(y):
                order = rng.permutation(i[y == label])
                donor[order] = np.roll(order, 1)
            assert (donor != i).all() and np.array_equal(y[donor], y)
            np.testing.assert_array_equal(np.sort(donor), i)
            cross_person += np.count_nonzero(person != person[donor])
            cross_fold += np.count_nonzero(fold != fold[donor])
    pairs = members * len(SEEDS)
    return dict(members=members, pairs=pairs, cross_person=cross_person, cross_fold=cross_fold,
                cross_person_pct=100*cross_person/pairs, cross_fold_pct=100*cross_fold/pairs,
                RD_mean_TV=tv/members)


def evaluate(archive, ds):
    folder = "extra" if ds == "UCI" else "imu"

    def read(path, name):
        return BytesIO(archive.read(f"KD_Joint_Experiments/{path}/{ds}_{name}"))

    d = pd.read_csv(read(folder, "index.csv"))
    test = d[d.held == int(ds == "USC")]
    assert (test.person.nunique(), len(test)) == SETS[ds]
    assert d.groupby("person").fold.nunique().eq(1).all()
    k = d.y.nunique()
    with np.load(read(folder, "teachers.npz"), allow_pickle=False) as data:
        teacher = np.sqrt(data["G"][0].astype(float).clip(1e-9))
        teacher /= teacher.sum(axis=-1, keepdims=True)
    out = teacher[d.fold.to_numpy(), np.arange(len(d))]
    rows = []
    for path, name, arms in [(folder, "cnn0.npz", "ES"), ("imu", "shared.npz", "D")]:
        with np.load(read(path, name), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["seeds"], SEEDS)
            assert data["epochs"][-1] == 30
            logits = data["logits"][:, :, -1]
            for arm in arms:
                j = data["arms"].tolist().index(arm)
                for seed, z in zip(SEEDS, logits[:, j], strict=True):
                    assert z.shape == (len(d), k) and np.isfinite(z).all()
                    z = z.astype(float) / 2
                    probs = np.exp(z - z.max(axis=1, keepdims=True))
                    probs /= probs.sum(axis=1, keepdims=True)
                    for person, g in test.groupby("person"):
                        y = g.y.to_numpy()
                        cm = np.bincount(k*y + z[g.index].argmax(1), minlength=k*k).reshape(k, k)
                        f1 = (200*cm.diagonal() / np.maximum(1, cm.sum(0)+cm.sum(1))).mean()
                        t, s = out[g.index], probs[g.index]
                        t = t - class_mean(t, y)
                        s = s - class_mean(s, y)
                        denom = np.linalg.norm(t) * np.linalg.norm(s)
                        assert denom > 0
                        cos = (t*s).sum() / denom
                        sqerr = np.square(t-s).sum() / len(y)
                        rows.append((ds, person, g.fold.iloc[0], seed, arm, f1, cos, sqerr))
    return rows, training(d, teacher)


def comparisons(scores):
    rows = []
    for baseline in ["D", "S"]:
        delta = scores.xs("E", level="arm", axis=1) - scores.xs(baseline, level="arm", axis=1)
        means = delta.groupby(["ds", "person"]).mean()
        for seed, people in [("mean", means)] + [(s, delta.xs(s, level="seed")) for s in SEEDS]:
            by_ds = people.groupby("ds").mean()
            for ds in [*SETS, "mean"]:
                v = people if ds == "mean" else people.loc[ds]
                effect = by_ds.mean() if ds == "mean" else by_ds.loc[ds]
                higher = v[v.cos > 1e-9]
                rows.append(dict(contrast="E-"+baseline, seed=seed, ds=ds, people=len(v),
                                 **effect.to_dict(), cos_up=len(higher),
                                 cos_up_F1_down=(higher.F1 < -1e-9).sum(),
                                 cos_up_F1_tie=(higher.F1.abs() <= 1e-9).sum(),
                                 cos_up_F1_up=(higher.F1 > 1e-9).sum(),
                                 sqerr_down=(v.sqerr < -1e-9).sum()))
    return pd.DataFrame(rows)


def main():
    index = ["ds", "person", "fold", "seed", "arm"]
    rows, targets = [], {}
    with ZipFile(ARCHIVE) as archive:
        for ds in SETS:
            records, targets[ds] = evaluate(archive, ds)
            rows.extend(records)
        with archive.open("KD_Joint_Experiments/check/person_metrics.csv.gz") as f:
            ref = pd.read_csv(f, compression="gzip").query("model == 'cnn' and epoch == 30")
    scores = pd.DataFrame(rows, columns=index+["F1", "cos", "sqerr"]).set_index(index, verify_integrity=True)
    np.testing.assert_allclose(scores.F1, ref.set_index(index).loc[scores.index, "F1"], atol=1e-9, rtol=0)
    wide = scores.unstack("arm")
    assert np.isfinite(wide.to_numpy()).all()
    summary = comparisons(wide)
    people = wide.groupby(["ds", "person", "fold"]).mean()
    people.columns = ["_".join(c) for c in people.columns]
    targets = pd.DataFrame.from_dict(targets, orient="index")
    people.to_csv(HERE / "people.csv", float_format="%.12f")
    summary.to_csv(HERE / "summary.csv", index=False, float_format="%.12f")
    targets.to_csv(HERE / "targets.csv", index_label="ds", float_format="%.12f")
    print(summary[summary.seed == "mean"].to_string(index=False))
    print(targets.to_string())


if __name__ == "__main__":
    main()
