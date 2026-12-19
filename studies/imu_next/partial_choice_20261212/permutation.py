"""Recording-label negative control. Inputs and role assignments remain unchanged."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from itertools import product
from pathlib import Path
import time

import numpy as np
import pandas as pd

import fit
from design import HERE, PRIVATE, MODES, METHODS, SEEDS, VIEWS, plan, layout, meta, macro, save


def initialize(folder, random_y):
    global PERM
    fit.initialize(folder, "inner")
    PERM = random_y


def worker(spec):
    turn, unit, branch, seed_id = spec
    mode, leaf, lat = fit.SPECS[branch]
    train, _, val = fit.inputs("roles", -1, turn, unit)
    idx = layout(fit.GROUPS[turn//3, turn%3])[0]
    y = PERM[seed_id, idx//3]
    if not lat:
        train, val = np.ascontiguousarray(train[:, :-1]), val[:, :-1]
    features = np.vstack([train, val])
    model = fit.forest(SEEDS[seed_id], leaf).fit(train, y)
    models = [model]
    if mode == 0:
        small = copy(model)
        small.n_estimators = 8
        small.estimators_ = model.estimators_[:8]
        models.append(small)
    all_p = np.array([m.predict(features) for m in models], dtype=np.int8)
    return unit, mode, seed_id, all_p[:, len(y):], macro(y, all_p[:, :len(y)])


def summarize(labels, predictions, train):
    # score[k, mode, method, view]
    score = np.stack([macro(np.repeat(y, 2), p.reshape(*p.shape[:-2], -1)).mean(axis=0)
                      for y, p in zip(labels, predictions)])
    mean_train = train.mean(axis=1)
    rows = []
    for m, mode in enumerate(MODES):
        g = score[:, m, 0] - score[:, m, 1]
        for v, name in enumerate(VIEWS[:-1]):
            x = score[:, m, :, v].T
            for u, method in enumerate(METHODS):
                rows.append((mode, method, name, mean_train[:, m, u].mean(), x[u].mean(),
                             *np.quantile(x[u], [.025, .975])))
            rows.append((mode, "native_minus_g", name, np.nan, g[:, v].mean(),
                         *np.quantile(g[:, v], [.025, .975])))
    save(pd.DataFrame(rows, columns=["mode", "method", "view", "fit", "f1", "p025", "p975"]),
         "permutation_scores.csv")
    changes = []
    for m, mode in enumerate(MODES):
        x = score[:, m, :, :]
        x = np.concatenate([x, x[:, :1]-x[:, 1:2]], axis=1)
        for u, method in enumerate((*METHODS, "native_minus_g")):
            a = x[:, u, 3] - x[:, u, 0]
            b = x[:, u, 8] - x[:, u, 5]
            for label, arr in (("A83-A0", a), ("B83-B0", b), ("excess", a-b)):
                changes.append((mode, method, label, arr.mean(), *np.quantile(arr, [.025, .975]),
                                (arr > 1e-10).sum(), (arr < -1e-10).sum(), len(arr)))
    save(pd.DataFrame(changes, columns=["mode", "method", "contrast", "difference", "p025", "p975",
                                        "positive", "negative", "permutations"]), "permutation_changes.csv")


def main(cache, jobs):
    dev = meta("dev")
    rng = np.random.default_rng(20261214)
    truth = dev.class_id.to_numpy(np.int8)
    labels = np.stack([rng.permutation(truth) for _ in SEEDS])
    assert np.all(np.sort(labels) == np.sort(truth))
    assert not np.any(np.all(labels == truth, axis=1))
    order = plan(dev)
    shape = (len(SEEDS), 2, len(MODES), 3, 10, len(dev), 2)
    pred = np.full(shape, -1, np.int8)
    train = np.full((len(SEEDS), 6, len(MODES), 3), np.nan)
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize,
                             initargs=(cache / PRIVATE, labels)) as pool:
        for turn in range(6):
            start = time.monotonic()
            d, r = divmod(turn, 3)
            _, a, b = layout(order[d, r])
            tasks = ((turn, u, br, k) for k, u, br in product(range(len(SEEDS)), range(3), range(3)))
            for u, m, k, p, f1 in pool.map(worker, tasks, chunksize=3):
                train[k, turn, m:m+len(p), u] = f1
                shaped = p.reshape(len(p), 2, len(a), 5, 2)
                for side, idx in enumerate((a, b)):
                    target = pred[k, d, m:m+len(p), u, side*5:(side+1)*5]
                    target[..., idx, :] = shaped[:, side].swapaxes(-3, -2)
            print("Negative control", turn+1, "of 6", round(time.monotonic()-start, 1), "s", flush=True)
    assert pred.min() >= 0 and np.isfinite(train).all()
    fit.persist(fit.PRED / "permuted.npz", labels=labels, pred=pred, train=train, seeds=SEEDS)
    summarize(labels, pred, train)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    main(args.cache, args.jobs)
