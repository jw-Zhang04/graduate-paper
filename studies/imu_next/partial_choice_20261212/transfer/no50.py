"""Post-hoc matched history sensitivity. Remove person 50 before pairing and fitting."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train import HERE, PRIVATE, NEW, K, MATCHED, forest, matrices, meta, reference_lists, tests

DROP = 50
CONTRASTS = ("seen", "new_pair", "seen_minus_new")
ARCHIVE = HERE / "no50.npz"


def write(name, rows):
    pd.DataFrame(rows).to_csv(HERE / f"no50_{name}.csv", index=False, float_format="%.10f")


def selected():
    dev, test = meta("dev"), tests()
    both = test[test.status.isin(CONTRASTS[:2])].groupby("person").status.nunique()
    people = np.array(sorted(set(both[both == 2].index) - {DROP}))
    target = test[test.person.isin(people)].reset_index(drop=True)
    assert len(people) == 30 and both.at[DROP] == 2 and len(dev) == 582
    assert target.status.value_counts().to_dict() == {"seen": 213, "new_pair": 66}
    assert target.record.is_unique and (dev.person == DROP).sum() == 3
    return dev, target, people


def schedules(dev, target, people):
    legacy, original = reference_lists(dev)
    pd.testing.assert_frame_equal(original.astype("int64"), pd.read_csv(HERE / "donors.csv"))
    original = original[original.person.isin(people)]
    assert len(original) == 4720 and original.same_platform.eq(1).all()
    assert original.equals(original.sort_values(["person", "seed", "class_id"]))
    old = np.full((40, 2, len(target), 3), -1, dtype=np.int8)
    rng = np.random.default_rng(121212)
    owners, y = dev.person.to_numpy(), dev.class_id.to_numpy()
    blocks = dev.groupby(["person", "class_id"], sort=True).indices
    donors, checks, plans = [], [], {}
    for who in people:
        test = target[target.person == who]
        before, swapped = legacy[who]
        with np.load(HERE / "history" / f"person_{who:02}.npz") as data:
            for key, expected in (("seeds", NEW), ("record", test.record), ("branches", MATCHED),
                                  ("without", before), ("with_person", swapped)):
                np.testing.assert_array_equal(data[key], expected)
            old[:, :, test.index, :] = data["pred"][:, 0, :, :, :]
        keep = owners[before] != DROP
        base = before[keep]
        np.testing.assert_array_equal(base, np.flatnonzero((owners != who) & (owners != DROP)))
        chosen = np.tile(base, (len(NEW), 1))
        own = dev[dev.person == who]
        np.testing.assert_array_equal(test.status == "seen", test.class_id.isin(own.class_id))
        assert own.platform.nunique() == 1 and np.unique(y[base]).size == K
        pool = dev.iloc[base]
        pool = pool[pool.platform == own.platform.iloc[0]]
        candidates = {c: np.sort(rows.person.unique()) for c, rows in pool.groupby("class_id")}
        rows = original[original.person == who]
        replaced = 0
        for row in rows.itertuples(index=False):
            c, k = row.class_id, int(row.seed-NEW[0])
            available = candidates[c]
            changed = row.donor == DROP
            donor = int(rng.choice(available)) if changed else int(row.donor)
            assert donor in available and donor not in (who, DROP)
            if changed:
                assert len(available) == 7
                replaced += 1
            src, dest = blocks[who, c], blocks[donor, c]
            positions = np.searchsorted(base, dest)
            assert len(src) == len(dest) == 3
            np.testing.assert_array_equal(base[positions], dest)
            chosen[k, positions] = src
            donors.append(dict(person=who, seed=row.seed, class_id=c, donor=donor,
                               redrawn=int(changed), eligible_donors=len(available), same_platform=1))
        assert np.count_nonzero(chosen != swapped[:, keep]) == 3*replaced
        assert (np.diff(np.sort(chosen, axis=1), axis=1) > 0).all()
        assert not np.any(owners[chosen] == DROP)
        assert (y[chosen] == y[base]).all()
        assert ((owners[chosen] == who).sum(axis=1) == len(own)).all()
        novel = test.loc[test.status == "new_pair", "class_id"].unique()
        fixed = np.isin(y[base], novel)
        assert (chosen[:, fixed] == base[fixed]).all()
        plans[int(who)] = (base, chosen)
        checks.append(dict(person=who, previous_records=len(before), training_records=len(base),
                           own_records=len(own), donor_rows=len(rows), redrawn=replaced,
                           unchanged_new_class_rows=int(fixed.sum()), seen=int((test.status == "seen").sum()),
                           new_pair=int((test.status == "new_pair").sum()), changed_labels=0,
                           changed_new_class_rows=0, excluded_rows_present=0))
    assert sum(row["redrawn"] for row in donors) == 32 and (old >= 0).all()
    return plans, old, donors, checks


def initialize(x, tx, y, plans, indices):
    global X, TEST, Y, PLAN, TARGETS, LIMIT
    LIMIT = threadpool_limits(limits=1)
    X, TEST, Y, PLAN, TARGETS = x, tx, y, plans, indices


def fit_pair(spec):
    who, k = spec
    base, swapped = PLAN[who]
    y = np.repeat(Y[base], 3)
    idx = TARGETS[who]
    t = TEST[idx].reshape(-1, 119)
    out = np.empty((2, len(idx), 3), dtype=np.int8)
    for arm, use in enumerate((base, swapped[k])):
        clf = forest(NEW[k], 1).fit(X[use].reshape(-1, 119), y)
        np.testing.assert_array_equal(clf.classes_, np.arange(K))
        out[arm] = clf.predict_proba(t).argmax(axis=1).reshape(-1, 3)
    return who, k, out


def train(cache, jobs, dev, target, people, plans):
    # Keep original development indices in the archive. Workers receive filtered matrices only.
    allowed = dev.person.to_numpy() != DROP
    index = np.full(len(dev), -1, dtype=int)
    index[allowed] = np.arange(allowed.sum())
    compact = {who: (index[a], index[b]) for who, (a, b) in plans.items()}
    assert all(min(a.min(), b.min()) >= 0 for a, b in compact.values())
    folder = cache / PRIVATE
    x = matrices(folder / "dev.npz", dev)[0, allowed]
    whole = tests()
    full = matrices(folder / "transfer" / "natural.npz", whole)
    mask = whole.person.isin(people).to_numpy()
    np.testing.assert_array_equal(whole.record[mask], target.record)
    tx = full[0, mask]
    y = dev.class_id.to_numpy()[allowed]
    indices = target.groupby("person").indices
    assert x.shape == (579, 3, 119) and tx.shape == (279, 3, 119) and DROP not in indices
    pred = np.full((40, 2, len(target), 3), -1, dtype=np.int8)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize,
                             initargs=(x, tx, y, compact, indices)) as pool:
        tasks = product(people, range(len(NEW)))
        for i, (who, k, out) in enumerate(pool.map(fit_pair, tasks, chunksize=2), 1):
            pred[k][:, indices[who], :] = out
            if i == 20 or i % 100 == 0:
                print(i*2, "/2400 fits", round(perf_counter()-start, 1), "s", flush=True)
    assert 0 <= pred.min() <= pred.max() < K
    return pred


def schedule_arrays(people, plans, target):
    lengths = [len(plans[p][0]) for p in people]
    return dict(people=people, record=target.record.to_numpy(), seeds=NEW, method="common_g",
                arms=["without", "with_person"], offsets=np.r_[0, np.cumsum(lengths)],
                without=np.concatenate([plans[p][0] for p in people]),
                with_person=np.hstack([plans[p][1] for p in people]))


def rates(pred, target, people):
    correct = pred == target.class_id.to_numpy()[:, None]
    result = np.empty((len(people), len(NEW), 2, 2))
    for i, who in enumerate(people):
        for j, status in enumerate(CONTRASTS[:2]):
            use = ((target.status == status) & (target.person == who)).to_numpy()
            result[i, :, :, j] = 100 * correct[:, :, use, :].mean(axis=(2, 3))
    return result


def signs(values, tag):
    return {tag+"_positive": (values > 1e-9).sum(), tag+"_zero": (abs(values) <= 1e-9).sum(),
            tag+"_negative": (values < -1e-9).sum()}


def score(old, pred, target, people):
    prior = rates(old, target, people)
    current = rates(pred, target, people)
    published = pd.read_csv(HERE / "matched_people.csv")
    published = published[published.method == "common_g"].set_index(["person", "subset"])
    for i, who in enumerate(people):
        for j, status in enumerate(CONTRASTS[:2]):
            row = published.loc[(who, status)]
            np.testing.assert_allclose(prior[i, :, :, j].mean(axis=0),
                [row.accuracy_without, row.accuracy_with], atol=1e-7, rtol=0)
    n = len(people)
    weights = np.random.default_rng(121207).multinomial(n, np.full(n, 1/n), 2000) / n
    summary, by_person, by_seed = [], [], []
    for name, val in (("score_only", prior), ("refit", current), ("refit_minus_score_only", current-prior)):
        changed = val[:, :, 1] - val[:, :, 0]
        cube = np.dstack((changed, changed[:, :, 0] - changed[:, :, 1]))
        pop, runs = cube.mean(axis=1), cube.mean(axis=0)
        point = pop.mean(axis=0)
        draws = weights @ pop
        radius = np.quantile(np.abs(draws-point).max(axis=1), 0.95)
        for j, contrast in enumerate(CONTRASTS):
            key = dict(analysis=name, contrast=contrast)
            summary.append(dict(key, people=n, point=point[j], simultaneous_low=point[j]-radius,
                simultaneous_high=point[j]+radius, **signs(pop[:, j], "people"), **signs(runs[:, j], "seed")))
            for i, who in enumerate(people):
                by_person.append(dict(key, person=who, delta=pop[i, j], **signs(cube[i, :, j], "seed")))
            for k, seed in enumerate(NEW):
                by_seed.append(dict(key, seed=seed, delta=runs[k, j], **signs(cube[:, k, j], "people")))
    write("effects", summary)
    write("people", by_person)
    write("seeds", by_seed)
    print(pd.DataFrame(summary).round(4).to_string(index=False))


def main(cache, jobs, score_only):
    dev, target, people = selected()
    plans, old, donors, checks = schedules(dev, target, people)
    print("Matched old schedule and 30 archived histories. Redraws:",
          sum(row["redrawn"] for row in donors), "/", len(donors), flush=True)
    expected = schedule_arrays(people, plans, target)
    if not score_only:
        if cache is None:
            raise ValueError("Pass the original cache for fitting.")
        pred = train(cache, jobs, dev, target, people, plans)
        np.savez_compressed(ARCHIVE, pred=pred, **expected)
    with np.load(ARCHIVE) as saved:
        for name, value in expected.items():
            np.testing.assert_array_equal(saved[name], value)
        pred = saved["pred"]
    assert pred.shape == old.shape and 0 <= pred.min() <= pred.max() < K
    score(old, pred, target, people)
    write("support", checks)
    write("donors", donors)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("cache", nargs="?", type=Path)
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.cache, args.jobs, args.score_only)
