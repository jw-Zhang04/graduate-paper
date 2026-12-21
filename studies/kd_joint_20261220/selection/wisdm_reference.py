"""Offline WISDM reference at fixed acceleration-only test times, after model selection."""
import os
from zipfile import ZipFile

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from cohorts import FOLDS, OUT, ce, inputs, verify_ledger, wisdm, wisdm_accel
from run import teacher_features


def probabilities(clf, x):
    # The original teacher stores float32 probabilities before temperature-2 softening.
    return ce.train.soften(clf.predict_proba(x).astype("float32"))


def refit(d, six, old):
    verify_ledger(d, wisdm.DEST)
    x = teacher_features(six)
    models = {}
    for h in FOLDS:
        fit = d.fold.to_numpy() != h
        clf = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=5, criterion="entropy",
                                   max_features="sqrt", class_weight="balanced", random_state=7201, n_jobs=1)
        clf.fit(x[fit], d.y.to_numpy()[fit])
        np.testing.assert_array_equal(clf.classes_, np.arange(old.shape[1]))
        np.testing.assert_array_equal(probabilities(clf, x[~fit]), old[~fit])
        models[h] = clf
    print("Exact replay of all", len(old), "archived reference rows", flush=True)
    return models


def align(test, acc):
    gyro = np.full_like(acc, np.nan)
    origins = {}
    with ZipFile(wisdm_accel.SOURCE) as z:
        for p, person in test.groupby("person"):
            rates = wisdm.stream(z, p, "gyro")
            for y, part in person.groupby("y"):
                g = rates[wisdm.ACT[y]].drop_duplicates()
                t, xyz = g.time.to_numpy(), g.values[:, 1:]
                assert np.all(np.diff(t) > 0)
                origins[p, y] = max(t[0], part.start_ns.iat[0]-part.window.iat[0]*2*wisdm.SEC)
                for i, start in part.start_ns.items():
                    w = wisdm.signal(t, xyz, start)
                    if w is not None:
                        gyro[i] = w
    valid = np.isfinite(gyro).all((1, 2))
    assert np.isnan(gyro[~valid]).all()
    return np.concatenate([acc, gyro], axis=2), valid, origins


def main():
    d, _, six, test, acc, _ = inputs("WISDM")
    with np.load(wisdm.DEST/"targets.npz") as source:
        old = source["reference"]
    models = refit(d, six, old)
    aligned, valid, origins = align(test, acc)
    keep = test[valid]
    assert keep.groupby(["person", "y"]).ngroups == 48*5
    x = teacher_features(aligned[valid])
    reference = np.full((len(test), old.shape[1]), np.nan)
    for h, clf in models.items():
        mask = keep.fold.to_numpy() == h
        assert set(d.person[d.fold != h]).isdisjoint(keep.person[mask])
        reference[keep.index[mask]] = probabilities(clf, x[mask])
    np.testing.assert_allclose(reference[valid].sum(1), 1, rtol=0, atol=1e-12)
    assert np.isnan(reference[~valid]).all()

    starts = [origins[p, y]+2*wisdm.SEC*i for p, y, i in d[["person", "y", "window"]].itertuples(index=False)]
    same = test.reset_index().merge(d.assign(start_ns=starts).reset_index(),
                                    on=["person", "y", "fold", "start_ns"], validate="1:1")
    assert len(same) == 2492
    np.testing.assert_array_equal(aligned[same.index_x], six[same.index_y])
    np.testing.assert_array_equal(reference[same.index_x], old[same.index_y])
    print("Identical six-axis windows and reference rows", len(same))
    print("Coverage", valid.sum(), "/", len(test), "by fold", keep.groupby("fold").size().to_list())
    print("Rejected by window", test.loc[~valid, "window"].value_counts().to_dict())
    y = keep.y.to_numpy()
    q = reference[valid]
    f1, _ = ce.train.by_person(np.log(q), y, keep.person.to_numpy())
    acc = keep.assign(correct=q.argmax(1) == y).groupby("person").correct.mean()
    print("Person-mean F1 and accuracy", f1, 100*acc.mean())
    np.savez_compressed(OUT/"WISDM/ref_acc.npz", reference=reference, valid=valid)


if __name__ == "__main__":
    main()
