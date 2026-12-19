"""Recover probability diagnostics on the development set with exact prediction replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import fit
from design import HERE, PRIVATE, K, METHODS, VIEWS, SEEDS, plan, layout, meta, macro, save

OUT = HERE / "diagnostics"
STAT = ("truth_probability", "true_minus_best_other", "brier")


def individual(prob, y):
    # prob[..., targets, classes]. All methods return the same fixed class order.
    assert prob.shape[-2:] == (len(y), K)
    np.testing.assert_allclose(prob.sum(axis=-1), 1, rtol=1e-6, atol=1e-7)
    oh = np.eye(K)[y]
    true = prob[..., np.arange(len(y)), y]
    margin = true - np.max(prob - 2*oh, axis=-1)
    brier = np.square(prob-oh).sum(axis=-1)
    return np.stack((true*100, margin*100, brier), axis=-1)


def by_class(measures, y):
    # Macro average. Full development labels have support for all 15 classes.
    assert np.unique(y).size == K
    return np.stack([measures[..., y == c, :].mean(axis=-2) for c in range(K)]).mean(axis=0)


def worker(spec):
    turn, unit, k = spec
    train, y, val = fit.inputs("roles", -1, turn, unit)
    learner = fit.forest(SEEDS[k], 1).fit(train, y)
    np.testing.assert_array_equal(learner.classes_, np.arange(K))
    p = learner.predict_proba(val)
    _, a, b = layout(fit.GROUPS[turn//3, turn%3])
    target = np.repeat(fit.Y[np.r_[a, b]], 10)
    return turn, unit, k, p.argmax(axis=-1).astype(np.int8), individual(p, target)


def frame(name, metrics, hard):
    # metrics[seeds, methods, views, stat], hard[seeds, methods, views]
    rows = []
    for u, method in enumerate(METHODS):
        for v, view in enumerate(VIEWS[:-1]):
            rows.append(dict(learner=name, method=method, view=view, f1=hard[:, u, v].mean(),
                             **dict(zip(STAT, metrics[:, u, v].mean(axis=0)))))
    return pd.DataFrame(rows)


def contrasts(name, metrics, hard):
    rows = []
    for key, values in [("macro_f1", hard)]+[(n, metrics[..., j]) for j, n in enumerate(STAT)]:
        gap = values[:, 0] - values[:, 1]
        a = gap[:, 3] - gap[:, 0]
        b = gap[:, 8] - gap[:, 5]
        rows.append(dict(learner=name, metric=key, A0=gap[:, 0].mean(), A83=gap[:, 3].mean(),
                         A_change=a.mean(), B_change=b.mean(), excess=(a-b).mean(),
                         positive_A=(a>1e-10).sum(), negative_A=(a<-1e-10).sum(), seeds=len(a)))
    return pd.DataFrame(rows)


def main(cache, jobs):
    OUT.mkdir(exist_ok=True)
    d = meta("dev")
    order = plan(d)
    y = np.repeat(d.class_id.to_numpy(), 2)
    with np.load(fit.key("roles", -1)) as baseline:
        hard = baseline["pred"][:, 0]
    out = np.full((*hard.shape, len(STAT)), np.nan, dtype=np.float32)
    checked = 0
    with ProcessPoolExecutor(max_workers=jobs, initializer=fit.initialize,
                             initargs=(cache / PRIVATE, "inner")) as pool:
        specs = product(range(6), range(3), range(len(SEEDS)))
        for turn, unit, k, h, m in pool.map(worker, specs, chunksize=3):
            direction, r = divmod(turn, 3)
            _, a, b = layout(order[direction, r])
            h = h.reshape(2, len(a), 5, 2)
            m = m.reshape(2, len(a), 5, 2, len(STAT))
            for side, idx in enumerate((a, b)):
                v = slice(side*5, side*5+5)
                existing = hard[direction, unit, k, v]
                np.testing.assert_array_equal(existing[:, idx], h[side].swapaxes(0, 1))
                checked += h[side].size
                view = out[direction, unit, k, v]
                view[:, idx] = m[side].swapaxes(0, 1)
            if unit == 2 and k == len(SEEDS)-1:
                print("Probability replay", turn+1, "of 6", flush=True)
    assert np.isfinite(out).all() and checked == hard.size
    agg = by_class(out.reshape(*hard.shape[:-2], -1, len(STAT)).astype(float), y)
    f1 = np.stack([macro(y, p.reshape(*p.shape[:-2], -1)) for p in hard]).mean(axis=0).transpose(1, 0, 2)
    means = agg.mean(axis=0).transpose(1, 0, 2, 3)
    save(frame("trees128", means, f1), "diagnostics/forest_probability.csv")
    save(contrasts("trees128", means, f1), "diagnostics/forest_changes.csv")
    fit.persist(OUT / "probability_by_seed.npz", truth_by_class=agg, labels=STAT, views=VIEWS[:-1],
                checked=checked, seeds=SEEDS)
    print("All hard predictions reproduced", checked, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        main(args.cache, args.jobs)
