"""Frozen phone cohort. Accept the original 24304932 ZIP or its sensor-only local subset."""
from pathlib import Path
from zipfile import ZipFile
import re
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
DATA = HERE.parents[2] / "data"
LOCAL = DATA / "AICOS-HAR_24304932_leg.zip"
PREFIX = "AICOS-HAR/"
ACT = ["Walking", "Running", "Upstairs", "Downstairs", "Sitting", "Standing"]
sys.path.insert(0, str(HERE.parent / "selection"))
from cohorts import wisdm


def inventory(z):
    files = set(z.namelist())
    meta = pd.read_csv(z.open(PREFIX + "metadata.csv"),
                       usecols=["AcquisitionID", "Position_FullName", "Fold"]).set_index("AcquisitionID")
    assert len(meta) == 5231 and meta.index.is_unique
    rows = []
    for key in sorted(files):
        if not key.endswith("_Leg/Accelerometer.txt"):
            continue
        _, person, trial, device, _ = key.split("/")
        act = trial.split("_")[0]
        if act not in ACT or re.fullmatch(r"W[0-9]+_Leg", device):
            continue
        name = "/".join([person, trial, device])
        position, original = meta.loc[name, ["Position_FullName", "Fold"]]
        gyro = PREFIX + name + "/Gyroscope.txt" in files
        rows.append((int(person[1:]), trial, device, ACT.index(act), name, position, original, gyro))
    a = pd.DataFrame(rows, columns="person trial device y name position original_fold gyro".split())

    def complete(frame):
        keys = ["person", "device"]
        n = frame[frame.gyro].groupby(keys).y.nunique()
        return pd.MultiIndex.from_frame(frame[keys]).isin(n[n == len(ACT)].index)

    a = a[complete(a)].copy()
    assert len(a) == 287 and a.person.nunique() == 25 and a.gyro.sum() == 284
    a["pocket"] = a.position.str.contains("Pocket")
    a["retain"] = False
    a.loc[a.pocket, "retain"] = complete(a[a.pocket])
    b = a[a.retain]
    assert (a.pocket.sum(), len(b), b.person.nunique(), b.gyro.sum()) == (261, 202, 22, 201)
    assert b.groupby("person").original_fold.nunique().eq(1).all()
    return a.sort_values(["person", "y", "trial", "device"]).reset_index(drop=True)


def sensor(z, name, stream, audit):
    x = np.loadtxt(z.open(PREFIX + name + "/" + stream + ".txt"), delimiter=",", ndmin=2)
    assert x.shape[1] == 4
    ok = np.isfinite(x).all() and len(x) > 1 and np.min(np.diff(x[:, 0])) >= 0
    if not ok:
        audit.append((name, stream, False, len(x), 0, None, None, None, None))
        return None
    t, at, n = np.unique(np.rint(x[:, 0]).astype("int64"), return_index=True, return_counts=True)
    xyz = np.add.reduceat(x[:, 1:], at, axis=0) / n[:, None]
    delta = np.diff(t) / 1e6
    audit.append((name, stream, True, len(x), len(t), t[0], t[-1], np.median(delta), delta.max()))
    return t, xyz


def prepare(path):
    rows, acc, both, counts, audit = [], [], [], [], []
    with ZipFile(path) as z:
        a = inventory(z)
        for r in a[a.retain].itertuples():
            imu = sensor(z, r.name, "Accelerometer", audit)
            gyro = sensor(z, r.name, "Gyroscope", audit) if r.gyro else None
            possible = valid = paired = 0
            if imu is not None:
                ta, av = imu
                possible = (ta[-1] - ta[0]) // (2 * wisdm.SEC)
                for j in range(possible):
                    start = ta[0] + j * 2 * wisdm.SEC
                    x = wisdm.signal(ta, av, start)
                    if x is None or np.sum(x * x) == 0:
                        continue
                    g = wisdm.signal(*gyro, start) if gyro is not None else None
                    rows.append((r.person, r.y, r.name, j, start, g is not None))
                    acc.append(x)
                    valid += 1
                    if g is not None:
                        both.append(np.column_stack([x, g]))
                        paired += 1
            counts.append((r.name, possible, valid, paired))

    a = a.merge(pd.DataFrame(counts, columns="name possible valid paired".split()), on="name", how="left")
    table = pd.DataFrame(rows, columns="person y name window start_ns paired".split())
    signals = np.stack(acc).astype("float32")
    raw = np.stack(both).astype("float32")
    np.testing.assert_array_equal(signals[table.paired], raw[:, :, :3])
    covered = table[table.paired].groupby("person").y.nunique()
    people = sorted(covered[covered == len(ACT)].index)
    assert len(people) >= 16
    folds = np.array_split(np.random.default_rng(20261222).permutation(people), 4)
    mapping = {p: h for h, seq in enumerate(folds) for p in seq}
    a["fold"] = a.person.map(mapping).astype("Int64")
    keep = table.person.isin(people)
    raw = raw[keep[table.paired].to_numpy()]
    signals = signals[keep]
    test = table[keep].reset_index(drop=True)
    test["fold"] = test.person.map(mapping)
    test["paired_row"] = -1
    test.loc[test.paired, "paired_row"] = np.arange(len(raw))
    train = test[test.paired].reset_index(drop=True)
    np.testing.assert_array_equal(signals[test.paired], raw[:, :, :3])
    assert np.isfinite(raw).all() and np.isfinite(signals).all()
    assert not test.duplicated(["name", "start_ns"]).any()
    _, same = np.unique(signals.reshape(len(signals), -1), axis=0, return_inverse=True)
    assert test.groupby(same).person.nunique().max() == 1
    assert train.groupby("person").fold.nunique().eq(1).all()
    assert train.groupby("person").y.nunique().eq(len(ACT)).all()
    assert (len(train) - train.groupby("fold").size()).max() <= 600 * 96
    persons = train.groupby(["person", "fold", "y"]).size().rename("train").to_frame()
    persons["evaluation"] = test.groupby(["person", "fold", "y"]).size()
    readings = pd.DataFrame(audit, columns="name sensor valid rows times start_ns end_ns median_ms max_ms".split())
    print("people by fold", {h: sorted(map(int, f)) for h, f in enumerate(folds)})
    print("windows", len(train), len(test), "same signal rows", len(test)-len(np.unique(same)))
    print("excluded people", sorted(set(a.person[a.retain])-set(people)))
    print("by class", persons.groupby("y").agg(["min", "median", "max", "sum"]))
    print("streams", readings.groupby("sensor").agg({"valid":"sum","median_ms":["min","median","max"]}))
    OUT.mkdir(exist_ok=True)
    for name, data in (("cohort", a), ("sensors", readings), ("coverage", persons.reset_index()),
                       ("train", train), ("evaluation", test)):
        data.to_csv(OUT / (name + ".csv"), index=False)
    np.savez_compressed(OUT / "signals.npz", six=raw, acc=signals)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else LOCAL)
