"""Replay a few transfer fits without importing the training or evaluation code."""
import argparse
import os
from pathlib import Path
import re
from zipfile import ZipFile

for key in ("MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(2101, 2141))
METHODS = ("common_g", "native")
BRANCHES = METHODS + ("shuffle", "motion", "audio", "no_lat", "leaf5", "majority")


def read_inputs(cache):
    folder = cache / HERE.parent.name
    dev = pd.read_csv(HERE.parent / "records.csv").query("part == 'dev'").reset_index(drop=True)
    test = pd.read_csv(HERE / "tests.csv")
    assert len(dev) == 582 and len(test) == 419 and test.status.ne("new_person").sum() == 412
    roles = set(zip(dev.person, dev.class_id))
    tags = ["seen" if (p, c) in roles else ("new_pair" if p in set(dev.person) else "new_person")
            for p, c in zip(test.person, test.class_id)]
    np.testing.assert_array_equal(tags, test.status)
    names = sorted(dev.label.unique())
    assert len(names) == 15
    with ZipFile(cache / "partition.zip") as z:
        folds = {uid: int(re.search(r"fold_(\d+)", name)[1])
                 for name in z.namelist() if "_test_" in name for uid in z.read(name).decode().split()}

    def matrix(table, directory, name):
        # Row-major expansion per recording instead of the training code's four-dimensional tensor.
        src = pd.read_csv(directory / "candidates.csv").iloc[table.record]
        for col in ("person", "label", "fold", "platform"):
            np.testing.assert_array_equal(src[col], table[col])
        np.testing.assert_array_equal(src.uid.map(folds), table.fold)
        np.testing.assert_array_equal(table.label.map(names.index), table.class_id)
        assert table.record.is_unique
        with np.load(directory / name) as z:
            np.testing.assert_array_equal(z["record"], table.record)
            np.testing.assert_array_equal(z["latitude"], src.latitude.to_numpy(np.float32))
            mfcc = z["natural"].reshape(-1, 52)
            lat = np.repeat(src.latitude.to_numpy(np.float32), 3)
            motion = z["acc"]
            values = {unit: np.column_stack((motion[:, col].reshape(-1, 66), mfcc, lat))
                      for unit, col in (("native", 0), ("common_g", 1))}
        assert all(x.shape == (len(table)*3, 119) and np.isfinite(x).all() for x in values.values())
        return values, src.timestamp.to_numpy()

    train_x, times = matrix(dev, folder, "dev.npz")
    test_x, _ = matrix(test, folder / "transfer", "natural.npz")
    return dev, test, train_x, test_x, times


def donor_replay(dev, times):
    # Generate the random choices in protocol order, including non-scored participants.
    block = {}
    platform = {}
    for i, row in dev.iterrows():
        block.setdefault((row.person, row.class_id), []).append(i)
        platform[row.person] = row.platform
    assert len(block) == 194 and all(len(b) == 3 and np.all(np.diff(times[b]) > 0)
                                     for b in block.values())
    rng = np.random.default_rng(121206)
    donor = {}
    rows = []
    for who in sorted(platform):
        classes = sorted(c for p, c in block if p == who)
        for seed in SEEDS:
            replace = {}
            for c in classes:
                candidates = sorted(p for p, k in block if k == c and p != who)
                same = [p for p in candidates if platform[p] == platform[who]]
                pool = same or candidates
                other = pool[rng.integers(len(pool))]
                replace.update(zip(block[other, c], block[who, c]))
                rows.append((who, seed, c, other, int(bool(same)), len(pool), len(dev)-3*len(classes)))
            donor[who, seed] = replace
    saved = pd.read_csv(HERE / "donors.csv")
    np.testing.assert_array_equal(rows, saved[["person", "seed", "class_id", "donor", "same_platform",
                                              "eligible_donors", "training_records"]])
    return donor


def windows(rows):
    return np.asarray([3*i+s for i in rows for s in (0, 1, 2)], dtype=int)


def model(seed, leaf=1):
    return ExtraTreesClassifier(n_estimators=128, criterion="entropy", max_features="sqrt",
                                min_samples_leaf=leaf, class_weight="balanced", bootstrap=False,
                                random_state=int(seed), n_jobs=1)


def check_history(dev, test, train_x, test_x, times):
    replacements = donor_replay(dev, times)
    rows = []
    y = dev.class_id.to_numpy()
    targets = []
    for who, target in test.groupby("person", sort=True):
        archive = HERE / "history" / f"person_{who:02}.npz"
        if set(target.status) == {"seen", "new_pair"} and archive.is_file():
            targets.append((who, target, archive))
    for who, target, archive in targets[:2]:
        base = dev.index[dev.person != who].to_numpy()
        own = set(y[dev.person == who])
        novel = set(target.class_id) - own
        plans = np.array([[replacements[who, seed].get(i, i) for i in base] for seed in SEEDS])
        unchanged = np.isin(y[base], list(novel))
        assert np.all(plans[:, unchanged] == base[unchanged])
        assert np.all(y[plans] == y[base]) and all(len(set(v)) == len(base) for v in plans)
        assert np.all((dev.person.to_numpy()[plans] == who).sum(1) == (dev.person == who).sum())
        with np.load(archive) as z:
            for key, expected in [("seeds", SEEDS), ("branches", METHODS), ("record", target.record),
                                  ("without", base), ("with_person", plans)]:
                np.testing.assert_array_equal(z[key], expected)
            predictions = z["pred"]
            stored_prior, stored_true = z["history_probability"], z["truth_probability"]
        truth = np.repeat(target.class_id.to_numpy(), 3)
        status = np.repeat(target.status.to_numpy(), 3)
        for seed in (2101, 2140):
            k = SEEDS.index(seed)
            for j, unit in enumerate(METHODS):
                query = test_x[unit][windows(target.index)]
                for h, ids in enumerate((base, plans[k])):
                    fit = model(seed).fit(train_x[unit][windows(ids)], np.repeat(y[ids], 3))
                    found = fit.predict(query)
                    p = fit.predict_proba(query)
                    np.testing.assert_array_equal(fit.classes_, np.arange(15))
                    # Use the complement to check mass assigned to the participant's old classes.
                    prior = 100 * (1 - p[:, [c not in own for c in fit.classes_]].sum(axis=1))
                    true = 100 * np.array([v[label] for v, label in zip(p, truth)])
                    ref = predictions[k, j, h].ravel()
                    prior_ref, true_ref = stored_prior[k, j, h].ravel(), stored_true[k, j, h].ravel()
                    np.testing.assert_array_equal(found, ref)
                    np.testing.assert_allclose(prior, prior_ref, rtol=0, atol=1e-5)
                    np.testing.assert_allclose(true, true_ref, rtol=0, atol=1e-5)
                    for subset in ("seen", "new_pair"):
                        use = status == subset
                        acc = 100 * accuracy_score(truth[use], found[use])
                        recorded = 100 * (ref[use] == truth[use]).mean()
                        assert abs(acc - recorded) < 1e-10
                        rows.append(dict(person=who, seed=seed, method=unit, history=("without","with")[h],
                                         subset=subset, train_records=len(ids), windows=int(use.sum()),
                                         mismatches=int((ref[use] != found[use]).sum()), accuracy=acc,
                                         accuracy_error=abs(acc-recorded), prior_probability=prior[use].mean(),
                                         prior_max_error=abs(prior[use]-prior_ref[use]).max(),
                                         true_max_error=abs(true[use]-true_ref[use]).max()))
    if rows:
        save(rows, "history")
    else:
        print("No completed history archive with both support categories yet.")


def shuffle_labels(dev):
    rng = np.random.default_rng(121205)
    truth = dev.class_id.to_numpy()
    masks = [np.where(dev.person == p)[0] for p in sorted(set(dev.person))]
    result = []
    for _ in SEEDS:
        row = truth.copy()
        for ids in masks:
            shuffled = ids.copy()
            rng.shuffle(shuffled)
            row[ids] = truth[shuffled]
            assert sorted(row[ids]) == sorted(truth[ids])
        result.append(row)
    return np.stack(result)


def check_regular(dev, test, train_x, test_x):
    archive = HERE / "regular.npz"
    if not archive.is_file():
        print("regular.npz not yet available. Rerun with --regular-only when ready.")
        return
    shuffle = shuffle_labels(dev)
    with np.load(archive) as z:
        for key, expected in [("shuffle", shuffle), ("branches", BRANCHES), ("seeds", SEEDS),
                              ("record", test.record), ("panels", np.arange(-1, 5))]:
            np.testing.assert_array_equal(z[key], expected)
        pred, train_f1 = z["pred"], z["training"]
    fitted = []
    # Include the class-deficient official panel and both endpoints of the seed range.
    cases = [(-1, 2101, "common_g"), (-1, 2140, "native"), (-1, 2140, "shuffle"),
             (0, 2101, "shuffle"), (1, 2101, "common_g"), (1, 2140, "shuffle"),
             (2, 2101, "native"), (3, 2140, "common_g"), (4, 2101, "shuffle")]
    for fold, seed, branch in cases:
        k, j = SEEDS.index(seed), BRANCHES.index(branch)
        retained = dev[dev.fold != fold]
        target = test if fold == -1 else test[test.fold == fold]
        overlap = set(retained.person) & set(target.person)
        if fold >= 0:
            assert not overlap
        y = shuffle[k, retained.index] if branch == "shuffle" else retained.class_id.to_numpy()
        unit = "native" if branch == "native" else "common_g"
        x = train_x[unit][windows(retained.index)]
        truth = np.repeat(y, 3)
        fit = model(seed).fit(x, truth)
        found = fit.predict(test_x[unit][windows(target.index)])
        ref = pred[int(fold >= 0), k, j][target.index].ravel()
        np.testing.assert_array_equal(found, ref)
        score = 100*f1_score(truth, fit.predict(x), labels=range(15), average="macro", zero_division=0)
        error = abs(score - train_f1[fold+1, k, j])
        assert error < 1e-10
        fitted.append(dict(panel=fold, seed=seed, branch=branch, training_records=len(retained),
                           training_classes=len(fit.classes_), common_people=len(overlap), windows=len(found),
                           mismatches=int((found != ref).sum()), training_macro_f1_error=error))
    save(fitted, "regular")


def save(rows, name):
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / f"verification_{name}.csv", index=False, float_format="%.12g")
    print(name, len(frame), "rows,", int(frame.windows.sum()), "windows,", int(frame.mismatches.sum()),
          "prediction discrepancies", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--regular-only", action="store_true", help="Skip history verification")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        data = read_inputs(args.cache)
        if not args.regular_only:
            check_history(*data)
        check_regular(*data[:4])
