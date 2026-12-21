"""Teacher refit and separate, accelerometer-defined evaluation windows."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE/"results"
REVIEW = ROOT/"review_1785bd2"
sys.path[:0] = [str(ROOT/"motion_kd/capacity"), str(REVIEW), str(REVIEW/"acc_only")]
from score_width import data, ce, pools, FIRST, wisdm
from run import build_targets
import wisdm_accel

KU_FILE = ROOT.parents[1]/"data/KU-HAR_v5_raw.zip"
ACT = (16, 15, 11, 14, 0, 1)
DS = ("MOT", "WISDM", "KU")
FOLDS = (0, 1, 2, 3)
SEEDS = (8101, 8102, 8103)


def steps(ds, h):
    return (400, 600, 350, 300)[h] if ds == "MOT" else 600


def ku_stream(x):
    # Numeric timestamps advance by 0.010 at 100 Hz, despite the release's "ms" label.
    t = np.rint(x[:, 0]*wisdm.SEC).astype(np.int64)
    assert np.isfinite(x).all() and 8e6 <= np.median(np.diff(t)) <= 12e6
    times, ix, count = np.unique(t, return_inverse=True, return_counts=True)
    xyz = np.zeros((len(times), 3))
    np.add.at(xyz, ix, x[:, 1:])
    return times, xyz/count[:, None]


def ku_windows(gyro):
    rows, windows, checks = [], [], []
    with ZipFile(KU_FILE) as z:
        files = []
        for name in sorted(z.namelist()):
            if name.endswith(".csv"):
                _, folder, file = name.split("/")
                files.append((int(file.split("_")[0]), int(folder.split(".")[0]), name))
        records = pd.DataFrame(files, columns=["person", "act", "path"])
        assert len(records) == 1945 and records.person.nunique() == 89
        chosen = records[records.act.isin(ACT)]
        complete = chosen[chosen.groupby("person").act.transform("nunique") == len(ACT)]
        assert len(complete) == 334 and complete.person.nunique() == 18
        for p, act, path in complete.itertuples(index=False):
            file = Path(path).name
            x = pd.read_csv(z.open(path), header=None, usecols=range(8 if gyro else 4)).to_numpy()
            backward = max(0., -np.diff(x[:, 0]).min())
            if backward > 1:
                checks.append((p, act, file, backward, 0, 0))
                continue
            ta, acc = ku_stream(x[:, :4])
            if gyro:
                tg, rates = ku_stream(x[:, 4:])
            n = (ta[-1]-ta[0])//(2*wisdm.SEC)
            valid = 0
            for j in range(n):
                start = ta[0]+j*2*wisdm.SEC
                v = wisdm.signal(ta, acc, start)
                if v is None:
                    continue
                if gyro:
                    w = wisdm.signal(tg, rates, start)
                    if w is None:
                        continue
                    v = np.column_stack([v, w])
                rows.append((p, ACT.index(act), file, j, start))
                windows.append(v)
                valid += 1
            checks.append((p, act, file, backward, n, valid))

    info = pd.DataFrame(checks, columns="person act file backward_s possible valid".split())
    assert info.loc[info.backward_s > 1, "file"].tolist() == ["1002_L_5.csv"]
    d = pd.DataFrame(rows, columns="person y file window start_ns".split())
    groups = np.array_split(np.random.default_rng(20261221).permutation(sorted(d.person.unique())), 4)
    d["fold"] = d.person.map({p: h for h, people in enumerate(groups) for p in people})
    assert d.groupby("fold").person.nunique().tolist() == [5, 5, 4, 4]
    return d, np.stack(windows).astype("float32"), info


def inputs(ds, save=False):
    """The reference index is used only for offline diagnostics, after selecting a model."""
    dest = OUT/ds
    if ds == "KU":
        test, a, info = ku_windows(False)
        d, six, both = ku_windows(True)
        keys = ["person", "y", "file", "window", "start_ns"]
        ref = pd.MultiIndex.from_frame(d[keys]).get_indexer(pd.MultiIndex.from_frame(test[keys]))
        assert (ref >= 0).sum() == len(d)
        np.testing.assert_array_equal(a[ref >= 0], six[ref[ref >= 0], :, :3])
        x = np.ascontiguousarray(six[:, :, :3])
        if save:
            info.assign(paired=both.valid).to_csv(dest/"recordings.csv", index=False)
    elif ds == "MOT":
        d, x, _, _ = data(ds)
        index, six = pools.trials(ds, d, with_gyro=True)
        pd.testing.assert_frame_equal(index, d[index.columns])
        np.testing.assert_array_equal(x, six[:, :, :3])
        ref = np.flatnonzero(d.view == "other")
        test, a = d.iloc[ref].reset_index(drop=True), x[ref]
    else:
        assert ds == "WISDM"
        d, six, _, _ = data(ds)
        x = six
        test, a, _ = wisdm_accel.build()
        # Dual-stream training windows and acceleration-only test windows have different origins.
        ref = np.full(len(test), -1, dtype=np.int64)

    for table, stream in ((d, x), (test, a)):
        assert len(table) == len(stream) and np.isfinite(stream).all()
        assert table.groupby("person").fold.nunique().eq(1).all()
        assert table.groupby("person").y.nunique().eq(d.y.nunique()).all()
        assert not table.duplicated().any()
        assert (np.square(stream[:, :, :3]).sum((1, 2)) > 0).all()
    pd.testing.assert_series_equal(test.groupby("person").fold.first(), d.groupby("person").fold.first())
    if save:
        _, id_ = np.unique(a.reshape(len(a), -1), axis=0, return_inverse=True)
        assert test.groupby(id_).person.nunique().max() == 1
        d.to_csv(dest/"train.csv.gz", index=False)
        test.assign(paired_row=ref).to_csv(dest/"evaluation.csv.gz", index=False)
    else:
        pd.testing.assert_frame_equal(d, pd.read_csv(dest/"train.csv.gz"))
        pd.testing.assert_frame_equal(test.assign(paired_row=ref), pd.read_csv(dest/"evaluation.csv.gz"))
    return d, x, six, test, a, ref


def teacher_dir(ds):
    return {"MOT": FIRST, "WISDM": wisdm.DEST, "KU": OUT/"KU"}[ds]


def verify_ledger(d, directory):
    z = pd.read_csv(directory/"teachers.csv", dtype=str, keep_default_na=False)
    assert len(z) == 28 and not z.duplicated(["excluded", "scored_fold"]).any()
    for row in z.itertuples():
        held = tuple(map(int, row.excluded.split("-"))) if row.excluded else ()
        j = int(row.scored_fold)
        use = ~d.fold.isin([*held, j])
        assert j not in held and set(held).issubset(FOLDS) and j in FOLDS
        assert int(row.fit_windows) == use.sum() and int(row.scored_windows) == (d.fold == j).sum()
        assert set(map(int, row.fit_people.split())) == set(d.person[use])
        assert set(d.person[use]).isdisjoint(d.person[~use])


def prepare(ds):
    dest = OUT/ds
    dest.mkdir(parents=True, exist_ok=True)
    d, _, six, test, _, ref = inputs(ds, save=True)
    print(ds, d.person.nunique(), "people", len(d), "fit", len(test), "eval", flush=True)
    start = perf_counter()
    with TemporaryDirectory(dir=dest) as tmp:
        target = dest if ds == "KU" else Path(tmp)
        arrays = build_targets(d.assign(**{"eval":False}), six, target)
        seconds = perf_counter()-start
        verify_ledger(d, target)
        if ds != "KU":
            with np.load(teacher_dir(ds)/"targets.npz") as old:
                assert set(arrays) == set(old.files)
                for name, value in arrays.items():
                    np.testing.assert_array_equal(value, old[name])
            pd.testing.assert_frame_equal(pd.read_csv(target/"teachers.csv"),
                                          pd.read_csv(teacher_dir(ds)/"teachers.csv"))
    pd.DataFrame([dict(ds=ds, people=d.person.nunique(), train=len(d), eval=len(test),
                       paired=(ref >= 0).sum(), fits=14, seconds=seconds, targets=len(arrays))]).to_csv(
        dest/"teacher_refit.csv", index=False)
    print(ds, "14 forests verified", round(seconds, 1), "s", flush=True)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or DS):
        prepare(ds)
