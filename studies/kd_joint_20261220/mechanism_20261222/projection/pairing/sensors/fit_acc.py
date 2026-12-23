"""Matched 3-axis teacher. The 6-axis teacher is replayed on the first seed in each fold."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from fit_pairing import base, labels, archive, SEEDS, FOLDS, torch
from allocation import inputs, tables, ce, streams, solve, appearances
from train_pairs import transformed


def batches(ds, tmp):
    if ds == "AICOS":
        d, _ = tables(ds)
        for h, t, held, x, test in base.aicos(tmp):
            if h == 0:
                with np.load(tmp / "signals.npz") as f:
                    raw = f["six"]
            yield h, t, held, x, test, raw[d.fold != h]
    else:
        d, x, raw, test, ev, _ = inputs(ds)

        def normalize(frame, signal):
            a = ce.worker_args(frame.assign(**{"eval": False}), signal, {})[0]
            return torch.from_numpy(a)

        data, query = normalize(d, x), normalize(test, ev)
        for h in FOLDS:
            fit, mask = (d.fold != h).to_numpy(), (test.fold == h).to_numpy()
            yield h, d[fit].reset_index(drop=True), test[mask], data[fit], query[mask].cuda(), raw[fit]


def teachers(t, raw, h):
    X = ce.train.teacher_features(raw)
    models = {}
    for v in FOLDS:
        if v == h:
            continue
        fit = t.fold != v
        assert h not in t.fold.values and set(t.person[fit]).isdisjoint(t.person[~fit])
        for dim in (32, 64):
            clf = ce.train.ExtraTreesClassifier(
                n_estimators=128,
                min_samples_leaf=5,
                criterion="entropy",
                max_features=8,
                class_weight="balanced",
                random_state=7201,
            )
            models[v, dim] = clf.fit(X[fit, :dim], t.y.values[fit])
            np.testing.assert_array_equal(clf.classes_, np.arange(t.y.nunique()))
    return models


def scores(models, features, frame, dim):
    q = np.empty((len(frame), frame.y.nunique()), dtype="float32")
    for v, ix in frame.groupby("fold").indices.items():
        pred = models[v, dim].predict_proba(features[ix, :dim])
        q[ix] = ce.train.soften(pred.astype("float32"))
    return q


def teacher_f1(frame, e):
    k = e.shape[1]
    pair = k * frame.y.to_numpy() + e.argmax(1)
    out = []
    for ix in frame.groupby("person").indices.values():
        m = np.bincount(pair[ix], minlength=k * k).reshape(k, k)
        out.append(200 * np.mean(m.diagonal() / (m.sum(0) + m.sum(1))))
    return np.mean(out)


def train(ds, tmp, source):
    start = perf_counter()
    rows, z = [], {}
    with np.load(P / f"{ds}.npz") as old:
        for h, t, held, x, test, raw in batches(ds, tmp):
            assert set(t.person).isdisjoint(held.person)
            n = 600 if ds == "AICOS" else base.steps(ds, h)
            k = t.y.nunique()
            weights = ce.weights(t.person.values, t.y.values, k)
            models = teachers(t, raw, h)
            for seed in SEEDS:
                stem = f"fold{h}_{seed}"
                if ds == "AICOS":
                    with np.load(tmp / "paired" / (stem + ".npz")) as saved:
                        idx, e6 = saved["ids"], saved["q_E"]
                else:
                    idx, e6 = source.pop((ds, h, seed))
                sched = streams(x, h, seed, n, k)
                ids, six, err = transformed(raw, h, seed, sched)
                np.testing.assert_array_equal(ids, idx)
                frame, _, _ = appearances(t, ids)
                w = weights[ids].reshape(n, -1)
                w = (w / w.sum(1, keepdims=True)).ravel()
                X = ce.train.teacher_features(six)
                del six
                if seed == SEEDS[0]:
                    np.testing.assert_array_equal(scores(models, X, frame, 64), e6)
                e3 = scores(models, X, frame, 32)
                swaps, a, stats = labels(e3, frame, w, seed, h)
                q = dict(orig=a.astype("float32"), **swaps)
                q["LS10"] = (0.9 * np.eye(k)[frame.y.values] + 0.1 / k).astype("float32")
                mid = {}
                end, pred, _, audit = solve(
                    x,
                    t,
                    test,
                    h,
                    seed,
                    n,
                    q,
                    h == 0 and seed == SEEDS[0],
                    presentations=sched,
                    criterion=base.soft_ce,
                    midpoint=mid,
                )
                np.testing.assert_array_equal(pred.pop("LS10")[: len(held)], old[stem + "_LS10"])
                for arm, value in pred.items():
                    z[stem + "_" + arm] = value[: len(held)]
                diag = base.monitor(t, held, x, test, mid["orig"], end["orig"])
                rows.append(
                    dict(
                        panel=ds,
                        h=h,
                        seed=seed,
                        steps=n,
                        replayed=True,
                        eager=audit.get("matches_eager", False),
                        view_error=err,
                        six_checked=seed == SEEDS[0],
                        teacher3=teacher_f1(frame, e3),
                        teacher6=teacher_f1(frame, e6),
                        **stats,
                        **diag,
                    )
                )
            print(ds, "fold", h, "seconds", round(perf_counter() - start, 1), flush=True)
    assert len(rows) == 24
    np.savez_compressed(HERE / f"{ds}.npz", **z)
    return rows


if __name__ == "__main__":
    base.setup()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    keys = {(p, h, s) for p in base.TREE if p != "AICOS" for h in FOLDS for s in SEEDS}
    source = {}
    for key, blob in archive("reviewer_views", ".npz", keys):
        with np.load(blob) as f:
            source[key] = f["ids"], f["q_syncE"]
    assert set(source) == keys
    rows = []
    with TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        for ds in base.TREE:
            print("Fitting", ds, flush=True)
            rows.extend(train(ds, Path(tmp), source))
            pd.DataFrame(rows).to_csv(HERE / "training.csv", index=False)
    torch.cuda.synchronize()
    assert not source and len(rows) == 96
