"""Recompute the paired IMU comparisons from saved predictions without running vendor code."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "archives/KD_Joint_Experiments_20261220.zip"
# people, folds, classes, evaluation windows
SETS = {"USC": (14, 7, 12, 660), "MHE": (10, 5, 12, 1200),
        "MOT": (24, 6, 6, 1440), "UCI": (21, 7, 6, 1260)}


def target_gaps(d, teacher):
    """H keeps E's true-class mass and D's conditional distribution over the rest."""
    gaps = []
    for h, q in enumerate(teacher):
        train = (d.fold != h) & (d.held == 0)
        y = d.y[train].to_numpy()
        exact = np.sqrt(q[train].astype(float).clip(1e-9))
        exact /= exact.sum(axis=1, keepdims=True)
        shared = pd.DataFrame(exact).groupby(y).transform("mean").to_numpy()
        i = np.arange(len(y))
        hybrid = shared * ((1-exact[i, y]) / (1-shared[i, y]))[:, None]
        hybrid[i, y] = exact[i, y]
        np.testing.assert_allclose(hybrid.sum(axis=1), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(pd.DataFrame(hybrid).groupby(y).mean(),
                                   pd.DataFrame(exact).groupby(y).mean(), atol=1e-12, rtol=0)
        gaps.append([(a * np.log(a / b)).sum(axis=1) for a, b in
                     [(exact, shared), (hybrid, shared), (exact, hybrid)]])
    total, truth, other = np.concatenate(gaps, axis=1)
    np.testing.assert_allclose(total, truth + other, rtol=0, atol=1e-12)
    return [len(total), total.mean(), truth.mean(), other.mean(), 100*other.sum()/total.sum()]


def rescore(archive, ds):
    n, folds, k, windows = SETS[ds]
    base = "extra" if ds == "UCI" else "imu"

    def read(folder, name):
        return BytesIO(archive.read(f"KD_Joint_Experiments/{folder}/{ds}_{name}"))

    d = pd.read_csv(read(base, "index.csv"))
    people = d.person.unique().copy()
    assert len(people) == n and set(d.y) == set(range(k))
    np.random.default_rng(24771).shuffle(people)
    fold = {p: i % folds for i, p in enumerate(people)}
    np.testing.assert_array_equal(d.fold, d.person.map(fold))
    if ds == "USC":
        np.testing.assert_array_equal(d.held, d.trial.isin([4, 5]))
    test = d[d.held == int(ds == "USC")]
    assert len(test) == windows and test.person.nunique() == n
    rows = []

    def score(model, arm, seed, logits):
        assert logits.shape == (len(d), k) and np.isfinite(logits).all()
        for person, g in test.groupby("person"):
            y = g.y.to_numpy()
            z = logits[g.index].astype(float)
            cm = np.bincount(k*y + z.argmax(1), minlength=k*k).reshape(k, k)
            f1 = (200 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean()
            nll = (np.logaddexp.reduce(z, axis=1) - z[np.arange(len(y)), y]).mean()
            rows.append((ds, model, person, fold[person], seed, arm, f1, nll))

    for folder, name, keep in [(base, "cnn0", "CE LS B C E P R S"),
                               ("imu", "shared", "D U"), ("imu", "control", "AE AB")]:
        with np.load(read(folder, name + ".npz"), allow_pickle=False) as a:
            np.testing.assert_array_equal(a["seeds"], [9101, 9102, 9103])
            assert a["epochs"][-1] == 30
            z = a["logits"][:, :, -1]
            for arm in keep.split():
                j = a["arms"].tolist().index(arm)
                for seed, logits in zip(a["seeds"], z[:, j], strict=True):
                    score("cnn", arm, seed, logits)
    with np.load(read("imu", "linear.npz"), allow_pickle=False) as a:
        for arm in ["C", "E"]:
            score("G0", arm, 0, a["logits"][a["arms"].tolist().index("G0" + arm)])
    with np.load(read(base, "teachers.npz"), allow_pickle=False) as a:
        for arm in ["A", "G"]:
            teacher = a[arm][0]
            if arm == "G":
                gaps = target_gaps(d, teacher)
            q = teacher[d.fold.to_numpy(), np.arange(len(d))]
            score("teacher", arm, 0, np.log(q.astype(float).clip(1e-9)))
    return rows, gaps


def main():
    key = "ds model person fold seed arm".split()
    with ZipFile(ARCHIVE) as archive:
        rows, gaps = [], {}
        for ds in SETS:
            data, gaps[ds] = rescore(archive, ds)
            rows.extend(data)
        with archive.open("KD_Joint_Experiments/check/person_metrics.csv.gz") as f:
            ref = pd.read_csv(f, compression="gzip").query("epoch == 30").set_index(key)
    scores = pd.DataFrame(rows, columns=key + ["F1", "NLL"]).set_index(key, verify_integrity=True)
    expected = ref.loc[scores.index, scores.columns]
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-9)
    print(f"{len(scores)} paired records checked, max error {(scores - expected).abs().max().max():.2g}")

    f = scores.xs("cnn", level="model").F1.unstack("arm")
    assert not f.isna().any().any()
    teacher = scores.xs("teacher", level="model").F1.unstack("arm")
    linear = scores.xs("G0", level="model").F1.unstack("arm")
    table = f.groupby("ds").mean().loc[list(SETS)]
    table["teacher_G-A"] = (teacher.G - teacher.A).groupby("ds").mean()
    table["linear_C-E"] = (linear.C - linear.E).groupby("ds").mean()
    loss = scores.xs("cnn", level="model").NLL.unstack("arm")
    table["NLL_D-E"] = (loss.D-loss.E).groupby("ds").mean()
    table.loc["mean"] = table.mean()
    diffs = {"D-E": f.D-f.E, "D-CE": f.D-f.CE, "E-CE": f.E-f.CE, "D-LS": f.D-f.LS,
             "D-U": f.D-f.U, "D-S": f.D-f.S, "E-S": f.E-f.S,
             "C-E": f.C-f.E, "E-B": f.E-f.B,
             "truth": ((f.P-f.B)+(f.E-f.R))/2, "other": ((f.R-f.B)+(f.E-f.P))/2,
             "E-P": f.E-f.P, "E-AE": f.E-f.AE, "B-AB": f.B-f.AB,
             "teacher_x_precision": (f.E-f.AE)-(f.B-f.AB)}
    np.testing.assert_allclose(diffs["truth"] + diffs["other"], diffs["E-B"], atol=1e-10)
    by_seed = pd.DataFrame(diffs).groupby(["ds", "seed"]).mean().groupby("seed").mean()
    v = pd.DataFrame(diffs).groupby(["ds", "person"]).mean()
    effects = v.groupby("ds").mean().loc[list(SETS)].T
    effects["mean"] = effects.mean(axis=1)
    effects = effects.join(by_seed.T.add_prefix("seed_"))
    effects["up"] = (v > 1e-9).sum()
    effects["tie"] = (v.abs() <= 1e-9).sum()
    effects["down"] = (v < -1e-9).sum()
    table.to_csv(HERE / "levels.csv", float_format="%.6f")
    effects.to_csv(HERE / "effects.csv", index_label="contrast", float_format="%.6f")
    targets = pd.DataFrame.from_dict(gaps, orient="index", columns=[
        "training_memberships", "kl_E_D", "kl_H_D", "kl_E_H", "other_percent"])
    targets.to_csv(HERE / "targets.csv", index_label="ds", float_format="%.6f")
    print(effects.round(3).to_string())


if __name__ == "__main__":
    main()
