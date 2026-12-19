"""Independent one-thread replay. Inner mode never reads locked feature arrays."""
import argparse
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.stats import kurtosis, skew
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
MODES = ("trees128", "trees8", "leaf5", "no_lat")
UNITS = ("native", "common_g", "rms")
PANELS = (-1, 0, 1, 2, 3, 4)
LEVELS = (0, 36, 52, 83, 84)


def score(y, p):
    return 100 * f1_score(y, p, labels=list(range(15)), average="macro", zero_division=0)


def features(folder, table, part):
    with np.load(folder / (part + ".npz")) as data:
        np.testing.assert_array_equal(data["record"], table.record)
        return {k: data[k] for k in data.files}


def motion(x):
    # Reproduce the 22 statistics per axis with NumPy/SciPy, independently of the notebook.
    q1, med, q3 = np.percentile(x, [25, 50, 75], axis=0)
    diff = x - x.mean(0)
    entropy = []
    for axis in x.T:
        p = np.unique(axis, return_counts=True)[1] / len(axis)
        entropy.append(-np.sum(p * np.log2(p)))
    return np.concatenate([
        x.mean(0), x.std(0, ddof=1), x.min(0), x.max(0), med, q3-q1, np.ptp(x, axis=0),
        np.abs(diff).mean(0), skew(x, bias=False), kurtosis(x, bias=False), (x*x).sum(0),
        np.sqrt((x*x).mean(0)), x.var(0, ddof=1), x.argmax(0), x.argmin(0),
        (diff**3).mean(0), (diff**4).mean(0), np.abs(np.diff(x, axis=0)).mean(0),
        np.abs(np.diff(x, n=2, axis=0)).mean(0), q1, q3, entropy])


def check_raw(folder, dev, bank):
    original = pd.read_csv(folder / "candidates.csv")
    rows = []
    for platform, sub in dev.groupby("platform"):
        for i in (sub.index[0], sub.index[-1]):
            rec = dev.loc[i]
            src = original.iloc[rec.record]
            assert (src.person, src.label, src.platform) == (rec.person, rec.label, platform)
            assert np.float32(src.latitude) == bank["latitude"][i]
            prefix = folder / "raw" / f"{src.person:02}_{int(src.timestamp)}"
            raw = np.loadtxt(str(prefix) + "_acc.dat")
            mfcc = np.loadtxt(str(prefix) + "_audio.dat", delimiter=",", usecols=range(13))
            t = raw[:, 0] - raw[0, 0]
            assert len(t) >= 600 and t[-1] >= 12 and (np.diff(t) > 0).all() and len(mfcc) >= 257
            scale = 9.80665 if platform == "android" else 1.
            np.testing.assert_allclose(np.linalg.norm(raw[:, 1:], axis=1).mean() / scale,
                                       src["raw_acc:magnitude_stats:mean"], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(mfcc[:, 0].mean(), src["audio_naive:mfcc0:mean"], atol=1e-5)

            def audio(start):
                v = mfcc[start:start+84]
                return np.r_[v.mean(0), v.std(0), v.min(0), v.max(0)]

            starts = ((0, 173), (39, 135), (55, 119), (86, 88), (87, 87))
            for h, pair in zip(LEVELS, starts):
                for start in pair:
                    assert len(set(range(start, start+84)) & set(range(87, 171))) == h
            np.testing.assert_allclose([audio(j) for j in (0, 87, 173)], bank["natural"][i],
                                       rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose([[audio(j) for j in pair] for pair in starts],
                                       bank["shifts"][i], rtol=1e-6, atol=1e-7)
            cuts = np.searchsorted(t, [0, 4, 8, 12])
            for slot, (a, b) in enumerate(zip(cuts, cuts[1:])):
                start = slot * 4
                assert b-a >= 2 and np.diff(np.r_[start, t[a:b], start+4]).max() <= .15
                grid = start + np.arange(400) / 100
                x = np.stack([np.interp(grid, t[a:b], raw[a:b, j]) for j in (1, 2, 3)], axis=1)
                x = resample_poly(x, up=1, down=5, axis=0, padtype="line")
                for u, factor in enumerate((1., scale, np.sqrt(np.mean(x*x)))):
                    np.testing.assert_allclose(motion(x / factor), bank["acc"][i, u, slot],
                                               rtol=1e-5, atol=1e-7)
            rows.append(dict(check="raw_dev", record=rec.record, platform=platform,
                             acc_values=3*3*66, audio_values=(3+10)*52))
    return rows


def fit_check(train, truth, test, expected, saved_fit, mode, unit, seed, **description):
    # The small model is fitted from scratch, never sliced out of a larger forest.
    clf = ExtraTreesClassifier(n_estimators=8 if mode == "trees8" else 128, n_jobs=1,
                               class_weight="balanced", criterion="entropy", max_features="sqrt",
                               bootstrap=False, min_samples_leaf=5 if mode == "leaf5" else 1,
                               random_state=seed)
    clf.fit(train, truth)
    actual = clf.predict(test)
    np.testing.assert_array_equal(actual, expected)
    trained = score(truth, clf.predict(train))
    np.testing.assert_allclose(trained, saved_fit, rtol=0, atol=1e-10)
    return dict(**description, mode=mode, method=unit, seed=seed, train_windows=len(truth),
                windows=len(actual), mismatches=int((actual != expected).sum()),
                train_f1_error=abs(trained - saved_fit))


def vector(bank, i, slot, mode, unit, shift=None):
    mfcc = bank["natural"][i, slot] if shift is None else bank["shifts"][i, shift, slot//2]
    parts = [bank["acc"][i, UNITS.index(unit), slot], mfcc]
    if mode != "no_lat":
        parts.append(bank["latitude"][i:i+1])
    return np.concatenate(parts)


def archived(base, name, rows, final=False):
    file = (ROOT if name.endswith("_-1") else base) / "predictions" / (name + ".npz")
    first = 1101 if final else 101
    with np.load(file) as data:
        np.testing.assert_array_equal(data["idx"], rows)
        np.testing.assert_array_equal(data["seeds"], range(first, first+40))
        pred, train = data["pred"], data["train"]
    assert 0 <= pred.min() <= pred.max() < 15
    return pred, train


def verify_roles(base, dev):
    roles = pd.read_csv(base / "roles.csv")
    rng = np.random.default_rng(1212)
    triples = []
    for _, group in dev.groupby("group", sort=True):
        assert len(group) == 3 and group.person.nunique() == group.class_id.nunique() == 1
        abc = group.record.tolist()
        rng.shuffle(abc)
        triples.append(abc)
    assert len(roles) == 6 * len(triples)
    for (direction, turn), sub in roles.groupby(["direction", "round"]):
        expected = [abc[turn:] + abc[:turn] for abc in triples]
        if direction:
            expected = [[b, a, c] for a, b, c in expected]
        np.testing.assert_array_equal(sub[["A", "B", "C"]], expected)
    return roles


def replay_roles(base, dev, bank, roles, panel, cases):
    allowed = dev[dev.fold != panel]
    pred, train_scores = archived(base, f"roles_{panel}", allowed.index)
    record_idx = dict(zip(dev.record, dev.index))
    col = {record: j for j, record in enumerate(allowed.record)}
    rows = []
    for direction, turn, mode, unit, seed in cases:
        assignments = roles[(roles.direction == direction) & (roles["round"] == turn)]
        m, u, k = MODES.index(mode), UNITS.index(unit), seed-101
        train, truth, test, expected = [], [], [], []
        for rec in assignments.itertuples():
            if rec.A not in col:
                assert rec.B not in col and rec.C not in col
                continue
            for record, slot in ((rec.A, 1), (rec.C, 0), (rec.C, 1), (rec.C, 2)):
                idx = record_idx[record]
                train.append(vector(bank, idx, slot, mode, unit))
                truth.append(dev.at[idx, "class_id"])
            # Deliberately traverse group, edge, source and overlap in a different order.
            for edge, slot in enumerate((0, 2)):
                for side, record in enumerate((rec.A, rec.B)):
                    for j in range(5):
                        test.append(vector(bank, record_idx[record], slot, mode, unit, j))
                        expected.append(pred[direction, m, u, k, 5*side+j, col[record], edge])
        assert len(train) == len(allowed) // 3 * 4 and len(test) == 5*len(train)
        rows.append(fit_check(np.stack(train), np.array(truth), np.stack(test), np.array(expected),
                              train_scores[direction, turn, m, u, k], mode, unit, seed,
                              check="roles", panel=panel, direction=direction, round=turn))
    return rows


def replay_natural(base, dev, bank, folds, cases, held=None):
    final = held is not None
    target, other = held if final else (dev, bank)
    name = ("outer_" if final else "subject_") + "_".join(map(str, folds))
    train_rows = dev[~dev.fold.isin(folds)]
    test_rows = target if folds == (-1,) else target[target.fold.isin(folds)]
    assert set(train_rows.record).isdisjoint(test_rows.record)
    if folds != (-1,):
        assert set(train_rows.person).isdisjoint(test_rows.person)
    pred, trained = archived(base, name, test_rows.index, final)
    rows = []
    for mode, unit, seed in cases:
        m, u, k = MODES.index(mode), UNITS.index(unit), seed-(1101 if final else 101)
        x = np.stack([vector(bank, i, slot, mode, unit) for i in train_rows.index for slot in (0, 1, 2)])
        y = np.repeat(train_rows.class_id.to_numpy(), 3)
        slots = (0, 1, 2) if final else (0, 2)
        z = np.stack([vector(other, i, slot, mode, unit) for i in test_rows.index for slot in slots])
        rows.append(fit_check(x, y, z, pred[m, u, k].ravel(), trained[m, u, k], mode, unit, seed,
                              check=name))
    return rows


def inner(base, dev, bank, folder):
    rows = check_raw(folder, dev, bank)
    roles = verify_roles(base, dev)
    cases = [(0, 0, "trees128", "native", 101), (0, 0, "trees8", "native", 101),
             (0, 1, "leaf5", "rms", 120), (0, 2, "trees128", "common_g", 139),
             (1, 0, "trees128", "native", 101), (1, 1, "no_lat", "common_g", 121),
             (1, 2, "trees128", "rms", 140)]
    rows.extend(replay_roles(base, dev, bank, roles, -1, cases))
    # In a running experiment only complete, atomically published archives qualify.
    for panel in (0, 1):
        if (base / "predictions" / f"roles_{panel}.npz").is_file():
            rows.extend(replay_roles(base, dev, bank, roles, panel, [cases[panel+3]]))
    for folds in ((0,), (0, 1)):
        name = "subject_" + "_".join(map(str, folds)) + ".npz"
        if (base / "predictions" / name).is_file():
            rows.extend(replay_natural(base, dev, bank, folds, [("trees128", "common_g", 102)]))
    return rows


def route_checks(base, locked, choices):
    policies = ["trees128/all/A0", "trees128/all/A83", "trees128/all/B0", "trees128/all/D",
                "trees128/fixed/common_g", "trees128/g_rms/A83", "capacity/all/B0", "capacity/all/D"]
    expected = None
    if (base / "outer_scores.csv").is_file():
        expected = pd.read_csv(base / "outer_scores.csv").set_index(["regime", "policy"])
    per_seed = None
    if (base / "outer_by_seed.npz").is_file():
        with np.load(base / "outer_by_seed.npz") as data:
            np.testing.assert_array_equal(data["seeds"], range(1101, 1141))
            per_seed = {(reg, name): data["scores"][i, j] for i, reg in enumerate(data["regimes"])
                        for j, name in enumerate(data["policies"]) if name in policies}
    rows = []
    truth = np.repeat(locked.class_id.to_numpy(), 3)
    for regime, panels in (("known", (-1,)), ("unseen", range(5))):
        routed = {key: np.full((len(locked), 3, 40), -1, dtype=np.int8) for key in policies}
        for panel in panels:
            idx = locked.index if panel == -1 else locked.index[locked.fold == panel]
            pred, _ = archived(base, f"outer_{panel}", idx, final=True)
            for policy, out in routed.items():
                pick = choices.loc[(panel, policy)]
                branch = pred[MODES.index(pick["mode"]), UNITS.index(pick["method"])]
                assert (out[idx] == -1).all()
                out[idx] = np.moveaxis(branch, 0, -1)
        for policy, out in routed.items():
            assert out.min() >= 0
            predictions = out.reshape(-1, 40).T
            f1 = [score(truth, v) for v in predictions]
            acc = [100*accuracy_score(truth, v) for v in predictions]
            row = dict(check="policy", regime=regime, policy=policy, windows=len(truth), seeds=40,
                       f1=np.mean(f1), accuracy=np.mean(acc))
            if expected is not None:
                ref = expected.loc[(regime, policy)]
                for metric in ("f1", "accuracy"):
                    error = abs(row[metric] - ref[metric])
                    assert error < 1e-7, (regime, policy, metric, error)
                    row[metric + "_error"] = error
            if per_seed is not None:
                ref = per_seed[regime, policy]
                np.testing.assert_allclose(f1, ref, rtol=0, atol=1e-10)
                row["max_seed_error"] = np.max(np.abs(f1-ref))
            rows.append(row)
    return rows


def outer(base, dev, bank, folder):
    required = [base / "choices.csv"] + [(ROOT if p == -1 else base) / "predictions" /
                                          f"outer_{p}.npz" for p in PANELS]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Outer replay requires all frozen choices and predictions: " + ", ".join(missing))
    choices = pd.read_csv(required[0]).set_index(["panel", "policy"], verify_integrity=True)
    assert set(choices.index.get_level_values("panel")) == set(PANELS)
    table = pd.read_csv(base / "records.csv")
    locked = table[table.part == "locked"].reset_index(drop=True)
    held = (locked, features(folder, locked, "locked"))
    rows = replay_natural(base, dev, bank, (-1,), [("trees128", "native", 1101),
                                                  ("no_lat", "common_g", 1120)], held)
    rows.extend(replay_natural(base, dev, bank, (1,), [("trees128", "common_g", 1140),
                                                      ("trees8", "common_g", 1140),
                                                      ("leaf5", "rms", 1121)], held))
    return rows + route_checks(base, locked, choices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("stage", choices=("inner", "outer"))
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    base = ROOT / "balanced" if args.balanced else ROOT
    folder = args.cache / ROOT.name
    table = pd.read_csv(base / "records.csv")
    dev = table[table.part == "dev"].reset_index(drop=True)
    fn = inner if args.stage == "inner" else outer
    with threadpool_limits(limits=1):
        checks = fn(base, dev, features(folder, dev, "dev"), folder)
    result = pd.DataFrame(checks)
    result.to_csv(base / f"verification_{args.stage}.csv", index=False, float_format="%.12g")
    replayed = result[result.mismatches.notna()]
    print(f"Verified {len(replayed)} independent fits and {int(replayed.windows.sum())} predictions.")
    print(result.check.value_counts().to_string())
