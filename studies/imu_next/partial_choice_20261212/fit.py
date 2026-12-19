"""Fit balanced forests on fixed development roles. Only 'outer' opens the held features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from itertools import combinations, product
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from design import (ROOT, HERE, BALANCED, PRIVATE, PANELS, FOLDS, LEVELS, MODES, METHODS, SEEDS, FINAL,
                    plan, layout, meta, macro, save)

PRED = HERE / "predictions"
# 8-tree predictions come from the first 8 trees in the main forest.
SPECS = ((0, 1, True), (2, 5, True), (3, 1, False))
CHUNK = 4


def features(folder, table, part):
    with np.load(folder / f"{part}.npz") as f:
        assert np.array_equal(table.record, f["record"])
        acc, natural, lat = f["acc"], f["natural"], f["latitude"]
        x = np.empty((3, len(table), 3, 119), dtype=np.float32)
        x[:, :, :, :66] = acc.transpose(1, 0, 2, 3)
        x[:, :, :, 66:118] = natural
        x[:, :, :, 118] = lat[:, None]
        if part == "locked":
            return x
        edges = np.repeat(x[:, :, None, [0, 2], :], len(LEVELS), axis=2)
        edges[:, :, :, :, 66:118] = f["shifts"]
        assert np.array_equal(edges[:, :, 0], x[:, :, [0, 2]])
        return x, edges


def initialize(folder, stage):
    global X, EDGE, HELD, Y, GROUPS, PARTITION, LOCK_FOLD, LIMIT
    LIMIT = threadpool_limits(limits=1)
    dev = meta("dev")
    X, EDGE = features(folder, dev, "dev")
    Y = dev.class_id.to_numpy(np.int8)
    PARTITION = dev.fold.to_numpy()
    GROUPS = plan(dev)
    if stage == "outer":
        test = meta("locked")
        HELD = features(folder, test, "locked")
        LOCK_FOLD = test.fold.to_numpy()


def inputs(stage, panel, turn, unit):
    if stage == "roles":
        r = GROUPS[turn//3, turn%3]
        train, a, b = layout(r[PARTITION[r[:, 0]] != panel])
        test = EDGE[unit, np.r_[a, b]].reshape(-1, 119)
        return X[unit].reshape(-1, 119)[train], Y[train//3], test
    if stage == "subject":
        exclude = np.isin(PARTITION, panel)
        test = X[unit, exclude][:, [0, 2]].reshape(-1, 119)
    else:
        exclude = PARTITION == panel
        test = HELD[unit, (LOCK_FOLD == panel) | (panel == -1)].reshape(-1, 119)
    return X[unit, ~exclude].reshape(-1, 119), np.repeat(Y[~exclude], 3), test


def forest(seed, leaf):
    return ExtraTreesClassifier(n_estimators=128, criterion="entropy", class_weight="balanced",
                                max_features="sqrt", min_samples_leaf=leaf, random_state=int(seed),
                                bootstrap=False, n_jobs=1)


def worker(spec):
    stage, panel, turn, unit, branch, first = spec
    mode, leaf, lat = SPECS[branch]
    train, y, test = inputs(stage, panel, turn, unit)
    if not lat:
        train, test = np.ascontiguousarray(train[:, :-1]), test[:, :-1]
    combined = np.vstack([train, test])
    seed_set = FINAL if stage == "outer" else SEEDS
    fits = []
    for seed in seed_set[first:first+CHUNK]:
        model = forest(seed, leaf).fit(train, y)
        models = [model]
        if mode == 0:
            small = copy(model)
            small.n_estimators = 8
            small.estimators_ = model.estimators_[:8]
            models.append(small)
        fits.append([m.predict(combined) for m in models])
    fits = np.array(fits, dtype=np.int8).swapaxes(0, 1)
    train_f1 = macro(y, fits[:, :, :len(train)])
    return (unit, mode, first, fits[:, :, len(train):], train_f1)


def run_job(pool, stage, panel, turn, n):
    seeds = FINAL if stage == "outer" else SEEDS
    pred = np.full((len(MODES), len(METHODS), len(seeds), n), -1, np.int8)
    scores = np.full(pred.shape[:3], np.nan)
    specs = ((stage, panel, turn, u, b, k) for k, u, b in product(
        range(0, len(seeds), CHUNK), range(3), range(len(SPECS))))
    for u, m, k, p, f1 in pool.map(worker, specs):
        assert p.shape[2] == n
        dst = (slice(m, m+len(p)), u, slice(k, k+p.shape[1]))
        pred[dst], scores[dst] = p, f1
    assert pred.min() >= 0 and np.isfinite(scores).all()
    return pred, scores


def persist(path, **data):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def key(stage, panel):
    name = "_".join(map(str, panel)) if isinstance(panel, tuple) else str(panel)
    base = ROOT / "predictions" if panel == -1 else PRED
    return base / f"{stage}_{name}.npz"


def roles(pool, dev, panel):
    eligible = dev.fold.to_numpy() != panel
    pos = np.flatnonzero(eligible)
    rev = np.full(len(dev), -1)
    rev[pos] = np.arange(len(pos))
    order = plan(dev)
    shape = (2, len(MODES), 3, len(SEEDS), 2*len(LEVELS), len(pos), 2)
    inner = np.full(shape, -1, dtype=np.int8)
    fit_scores = np.empty((2, 3, len(MODES), 3, len(SEEDS)))
    for turn in range(6):
        now = time.monotonic()
        d, r = divmod(turn, 3)
        block = order[d, r]
        _, a, b = layout(block[eligible[block[:, 0]]])
        assert np.all(rev[np.r_[a, b]] >= 0)
        pred, scores = run_job(pool, "roles", panel, turn, len(a)*4*len(LEVELS))
        fit_scores[d, r] = scores
        p = pred.reshape(*pred.shape[:3], 2, len(a), len(LEVELS), 2)
        for side, idx in enumerate((a, b)):
            section = inner[d, :, :, :, side*len(LEVELS):(side+1)*len(LEVELS)]
            assert np.all(section[..., rev[idx], :] == -1)
            section[..., rev[idx], :] = p[:, :, :, side].swapaxes(-3, -2)
        print("panel", panel, "role", turn+1, "of 6", round(time.monotonic()-now, 1), "s", flush=True)
    assert inner.min() >= 0
    persist(key("roles", panel), pred=inner, train=fit_scores, idx=pos, seeds=SEEDS)


def partition(pool, stage, dev, panel):
    if stage == "subject":
        pos = np.flatnonzero(dev.fold.isin(panel))
        edges = 2
    else:
        locked = meta("locked")
        pos = np.flatnonzero((locked.fold == panel) | (panel == -1))
        edges = 3
    start = time.monotonic()
    p, train = run_job(pool, stage, panel, 0, len(pos)*edges)
    persist(key(stage, panel), pred=p.reshape(*p.shape[:3], len(pos), edges), train=train,
            idx=pos, seeds=FINAL if stage == "outer" else SEEDS)
    print(stage, panel, "complete", round(time.monotonic()-start, 1), "s", flush=True)


def schedule(dev):
    rows = []
    for f in PANELS:
        for g in FOLDS:
            if g == f:
                continue
            train = dev[~dev.fold.isin((f, g))]
            val = dev[dev.fold == g]
            assert set(train.person).isdisjoint(val.person)
            rows.append(dict(panel=f, validation_fold=g, train_people=train.person.nunique(),
                             train_windows=3*len(train), train_classes=train.class_id.nunique(),
                             val_people=val.person.nunique(), val_windows=2*len(val),
                             val_classes=val.class_id.nunique(),
                             no_training_for=int((~val.class_id.isin(train.class_id)).sum())*2))
    save(pd.DataFrame(rows), "subject_support.csv")
    order = plan(dev)
    table = []
    for d, r in np.ndindex(2, 3):
        a, b, c = (dev.record.to_numpy()[idx] for idx in order[d, r].T)
        table.append(pd.DataFrame(dict(direction=d, round=r, A=a, B=b, C=c)))
    save(pd.concat(table), "roles.csv")


def main(cache, stage, jobs, resume):
    PRED.mkdir(exist_ok=True)
    dev = meta("dev")
    if stage == "outer":
        from select_model import verify_lock
        verify_lock()
        assert not np.intersect1d(SEEDS, FINAL).size
    else:
        schedule(dev)
    tasks = ([("roles", f) for f in PANELS] +
             [("subject", pair) for i in (1, 2) for pair in combinations(FOLDS, i)]
             if stage == "inner" else [("outer", f) for f in PANELS])
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize,
                             initargs=(cache / PRIVATE, stage)) as pool:
        for sub, panel in tasks:
            if BALANCED and panel == -1:
                assert key(sub, panel).exists()
                continue
            if resume and key(sub, panel).exists():
                print("resuming after", sub, panel, flush=True)
                continue
            if sub == "roles":
                roles(pool, dev, panel)
            else:
                partition(pool, sub, dev, panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("stage", choices=("inner", "outer"))
    parser.add_argument("--jobs", type=int, default=7)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--resume", action="store_true", help="use only with identical data and specifications")
    args = parser.parse_args()
    main(args.cache, args.stage, args.jobs, args.resume)
