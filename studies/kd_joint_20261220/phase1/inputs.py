"""Rebuild the joint archive's windows and split whole recordings for phase 1."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = {"USC": "USC-HAD.zip", "MOT": "MotionSense_A_DeviceMotion.zip"}
MOT = [("dws", (1, 2, 11)), ("ups", (3, 4, 12)), ("wlk", (7, 8, 15)),
       ("jog", (9, 16)), ("std", (6, 14)), ("sit", (5, 13))]


def _ten(n):
    return np.linspace(0, n - 1, min(10, n)).round().astype(int)


def _archive_windows(ds):
    d = pd.read_csv(HERE / f"{ds}_index.csv")
    people, classes = (14, 12) if ds == "USC" else (24, 6)
    expected = {(p, y) for p in range(1, people + 1) for y in range(classes)}
    if ds == "USC":
        expected -= {(3, 7), (5, 7), (14, 2)}  # zero-based y
    groups = d.groupby(["person", "y"], sort=False)
    assert d.ds.eq(ds).all() and set(groups.groups) == expected
    assert d.groupby("person").fold.nunique().eq(1).all()
    assert d.held.eq(d.trial.gt(3) if ds == "USC" else 0).all()
    d["eval"] = d.trial.gt(3) if ds == "USC" else d.trial.eq(groups.trial.transform("max"))
    waves = [None] * len(d)
    pools = {}
    with ZipFile(ROOT / "data" / RAW[ds]) as z:
        for (p, y), g in groups:
            if ds == "USC":
                assert set(g.trial) == set(range(1, 6))
                for t, rec in g.groupby("trial"):
                    m = loadmat(BytesIO(z.read(f"USC-HAD/Subject{p}/a{y+1}t{t}.mat")), squeeze_me=True)
                    label = m.get("activity_number", m.get("activity_numbr"))
                    assert (int(m["subject"]), int(label), int(m["trial"])) == (p, y+1, t)
                    a = m["sensor_readings"]
                    s = len(a) // 2 - 300
                    assert s >= 0 and rec.start.tolist() == [s, s+400]
                    for i, start in rec.start.items():
                        waves[i] = a[start:start+200].reshape(100, 2, 6).mean(1)
            else:
                action, trials = MOT[y]
                assert set(g.trial) == set(trials)
                candidates = []
                # The archive sampled across recordings in filename order, e.g. 1, 11, 2.
                for t in sorted(trials, key=str):
                    frame = pd.read_csv(z.open(f"A_DeviceMotion_data/{action}_{t}/sub_{p}.csv"))
                    assert np.array_equal(frame.iloc[:, 0], np.arange(len(frame)))
                    gravity, user, gyro = [frame[[f"{k}.{c}" for c in "xyz"]].to_numpy()
                                           for k in ("gravity", "userAcceleration", "rotationRate")]
                    a = np.c_[gravity + user, gyro]
                    starts = range(0, len(a)-99, 100)
                    candidates.extend((t, s) for s in starts)
                    for i, s in g.start[g.trial == t].items():
                        waves[i] = a[s:s+100]
                    if t == max(trials):
                        pools[p, y] = [a[s:s+100] for s in starts]
                np.testing.assert_array_equal(g[["trial", "start"]], np.array(candidates)[_ten(len(candidates))])
    x = np.stack(waves).astype("float32")
    assert x.shape == (len(d), 100, 6) and np.isfinite(x).all()
    return d, x, pools


def _split(d, x, pools):
    if pools:
        rows, waves = [], []
        for r in d[d["eval"]].drop_duplicates(["person", "y"]).itertuples():
            pool = pools[r.person, r.y]
            for j in _ten(len(pool)):
                rows.append((r.ds, r.person, r.y, r.trial, j*100, r.held, r.fold, True))
                waves.append(pool[j])
        fit = ~d["eval"]
        d = pd.concat([d[fit], pd.DataFrame(rows, columns=d.columns)], ignore_index=True)
        x = np.concatenate([x[fit], np.stack(waves).astype("float32")])
    recordings = d.groupby(["person", "y", "trial"])
    assert recordings["eval"].nunique().eq(1).all()
    assert recordings.start.diff().dropna().ge(100 if pools else 200).all()
    counts = d.groupby(["person", "y", "eval"]).size().unstack(fill_value=0)
    assert counts.shape[1] == 2 and counts.ge(2).all().all()
    assert x.shape == (len(d), 100, 6) and np.isfinite(x).all()
    return d, x


def load_data(ds):
    """Use d['eval'] for the phase 1 split. The original held flag stays unchanged."""
    return _split(*_archive_windows(ds))


def teacher_features(x):
    """Archive G features in acceleration, gyroscope order."""
    def summary(v):
        a = np.concatenate([v, np.linalg.norm(v, axis=-1, keepdims=True)], axis=-1)
        return np.concatenate([a.mean(1), a.std(1), a.min(1), a.max(1),
                               *np.percentile(a, [25, 50, 75], axis=1),
                               np.abs(np.diff(a, axis=1)).mean(1)], axis=1).astype("float32")

    acc = x[:, :, :3]
    acc = acc / np.sqrt((acc*acc).mean((1, 2), keepdims=True))
    features = np.c_[summary(acc), summary(x[:, :, 3:])]
    assert features.shape == (len(x), 64) and np.isfinite(features).all()
    return features


if __name__ == "__main__":
    stats = []
    for ds in RAW:
        original, raw, pools = _archive_windows(ds)
        d, x = _split(original, raw, pools)
        teacher_features(x)
        for (p, y), g in original.groupby(["person", "y"]):
            train, test = g[~g["eval"]], g[g["eval"]]
            pool = pools.get((p, y))
            count = len(test) if pool is None else len(pool)
            selected = d[(d.person == p) & (d.y == y) & d["eval"]]
            retained = len(selected.merge(test, on=["trial", "start"]))
            stats.append((ds, p, y, g.fold.iat[0], "|".join(map(str, sorted(set(train.trial)))),
                          "|".join(map(str, sorted(set(test.trial)))), len(train), len(test),
                          "archive" if pool is None else "uniform_up_to_10", count, len(selected), retained))
    pd.DataFrame(stats, columns="ds person y fold fit_trials eval_trials fit_windows archive_eval_windows "
                 "eval_policy eval_candidates eval_windows retained_eval_windows".split()).to_csv(HERE / "inputs.csv", index=False)
