"""Reconstruct OOF supervision forests and predict held-out development subjects.
Run with the versions recorded in README.md. No h0 signals or validation labels used for fitting.
"""
from pathlib import Path
from io import BytesIO
import os, sys
from zipfile import ZipFile
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier

OUT = Path(__file__).resolve().parent
V = OUT.parent
DOWNLOAD = Path.home() / "Downloads"
CACHE = V / "runs" / "teacher_overlap_20261231"
os.environ["HAR_REPO"] = str(V.parents[2])
os.environ["HAR_DATA"] = str(V.parents[2] / "data")
sys.path[:0] = [str(V / "cloud_intervention_1f00449d/investigation"), str(V.parent / "phase1")]
from prepare import read
from inputs import teacher_features


def forest():
    return ExtraTreesClassifier(
        n_estimators=128,
        criterion="entropy",
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        random_state=7201,
        n_jobs=3,
    )


def rebuild(ds, design, gait):
    t, x = read(ds)
    ref = pd.read_csv(BytesIO(gait.read(f"gait/{ds}_arrow.csv.gz")), compression="gzip")
    pd.testing.assert_frame_equal(t, ref[t.columns], check_dtype=False)
    assert set(t.fold) == {1, 2, 3} and t.groupby("person").fold.nunique().max() == 1
    features = teacher_features(x)
    k = t.y.nunique()
    audit = []
    for h in (1, 2, 3):
        mask = t.fold.to_numpy() == h
        a = t[~mask].reset_index(drop=True)
        b = t[mask]
        f = features[~mask]
        y = a.y.to_numpy()
        assert set(a.person).isdisjoint(b.person)
        data = BytesIO(design.read(f"investigation/results/runs/{ds}_{h}.npz"))
        with np.load(data, allow_pickle=False) as z:
            ref = dict(z)
        for key, v in [("train_idx", a.row), ("eval_idx", b.row), ("subject", b.person), ("y", b.y)]:
            np.testing.assert_array_equal(v, ref[key])
        folds = np.array_split(np.random.default_rng(36100).permutation(np.unique(a.person)), 3)
        g = a.groupby(["person", "y"]).ngroup().to_numpy()
        w = 1 / np.bincount(g)[g]
        pred = {}
        for axis in (3, 6):
            nf = 32 if axis == 3 else 64
            oof = np.full((len(y), k), np.nan)
            held = []
            for people in folds:
                val = a.person.isin(people).to_numpy()
                clf = forest()
                clf.fit(f[~val, :nf], y[~val])
                np.testing.assert_array_equal(clf.classes_, np.arange(k))
                oof[val] = clf.predict_proba(f[val, :nf])
                held.append(clf.predict_proba(features[mask, :nf]))
            np.testing.assert_allclose(oof.sum(1), 1)
            q = np.sqrt(np.maximum(oof, 1e-9))
            q /= q.sum(1, keepdims=True)
            q[np.arange(len(y)), y] = 0
            r = np.eye(k)[y].T @ (w[:, None] * q)
            r /= r.sum(1, keepdims=True)
            err = np.abs(q.sum(1) - ref[f"err{axis}"])
            delta = np.abs(r - ref[f"P{axis}"])
            audit.append(
                dict(
                    ds=ds,
                    h=h,
                    axis=axis,
                    n_train=len(y),
                    n_eval=len(b),
                    n_people=b.person.nunique(),
                    max_error=err.max(),
                    n_above_tol=int((err > 2e-7).sum()),
                    mae=err.mean(),
                    max_prior=delta.max(),
                    numpy=np.__version__,
                    sklearn=sklearn.__version__,
                )
            )
            print(ds, h, axis, err.max(), int((err > 2e-7).sum()), delta.max(), flush=True)
            pred[f"t{axis}"] = np.stack(held)
            pred[f"pass{axis}"] = np.array([err[a.person.isin(ids)].max() <= 2e-7 for ids in folds])
            # Matched-data diagnostic only. This fit never supplied any student targets.
            pred[f"full{axis}"] = forest().fit(f[:, :nf], y).predict_proba(features[mask, :nf])[None]
        np.savez_compressed(CACHE / f"{ds}_{h}.npz", row=b.row, person=b.person, y=b.y, **pred)
    return audit


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    rows = []
    with ZipFile(DOWNLOAD / "HAR_Intervention_1f00449d.zip") as design, ZipFile(
        DOWNLOAD / "HAR_Gait_23d3fcea.zip"
    ) as gait:
        for ds in ("AICOS", "MOT", "KU", "WISDM"):
            rows.extend(rebuild(ds, design, gait))
    pd.DataFrame(rows).to_csv(OUT / "alignment.csv", index=False)
