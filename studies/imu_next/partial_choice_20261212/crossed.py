"""Within-fit 2x2 check: training-recording exposure in movement versus sound."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import fit
from bootstrap import draws, score_weighted
from design import PRIVATE, DRAWS, SEEDS, LEVELS, K, layout, meta, plan, macro, save
from probability import OUT
from vote_sources import explain, FIELDS

CELLS = ("AA", "AB", "BA", "BB")    # movement, then sound
DESIGNS = (("trees128", 0, 119), ("no_lat", 3, 118))
# For every pair of seed and preprocessing, all cells share one fit.
COEF = np.array([[0, 0, 1, -1], [1, -1, 0, 0], [1, -1, -1, 1], [1, 0, 0, -1]])
CONTRASTS = ("B_motion", "A_motion", "interaction", "previous_diagonal")


def worker(spec):
    turn, unit, k, dim = spec
    d, r = divmod(turn, 3)
    tr, a, b = layout(fit.GROUPS[d, r])
    side = dict(A=a, B=b)
    cross = []
    for m, s in CELLS:
        rows = fit.EDGE[unit, side[m], :, :, :dim].copy()
        rows[..., 66:118] = fit.EDGE[unit, side[s], :, :, 66:118]
        cross.append(rows)
    test = np.stack(cross).reshape(-1, dim)
    group = np.tile(np.repeat(np.arange(len(a)), len(LEVELS)*2), len(CELLS))
    x = np.ascontiguousarray(fit.X[unit].reshape(-1, 119)[tr, :dim])
    y = fit.Y[tr//3]
    truth = fit.Y[a[group]]
    assert np.array_equal(y[4*group], truth) and np.array_equal(truth, fit.Y[b[group]])
    model = fit.forest(SEEDS[k], 1).fit(x, y)
    who = fit.SUBJECT[tr//3]
    votes, hard, err, _, _ = explain(model, x, y, who, test, truth, group)
    shape = (len(CELLS), len(a), len(LEVELS), 2)
    v = votes[:, :4].reshape(*shape, 4).mean(axis=3)
    return turn, unit, k, hard.reshape(shape), v, err


def init(folder):
    fit.initialize(folder, "inner")
    fit.SUBJECT = meta("dev").person.to_numpy()


def recover(pool, mode, midx, dim, dev):
    roles = plan(dev)
    pred = np.full((2, len(SEEDS), 2, 4, len(LEVELS), len(dev), 2), -1, np.int8)
    scores = np.zeros((*pred.shape[1:-1], 4))
    with np.load(fit.key("roles", -1)) as src:
        oracle = src["pred"][:, midx, :2]
        np.testing.assert_array_equal(src["seeds"], SEEDS)
    assert np.array_equal(dev.person.to_numpy()[roles], np.broadcast_to(
        dev.person.to_numpy()[roles[..., :1]], roles.shape))
    checked = 0
    worst = 0.
    configs = product(range(6), range(2), range(len(SEEDS)), (dim,))
    for turn, unit, k, hard, values, err in pool.map(worker, configs, chunksize=2):
        d, r = divmod(turn, 3)
        _, a, b = layout(roles[d, r])
        for j, idx in enumerate((a, a, b, b)):
            target = pred[d, k, unit, j]
            assert (target[:, idx] == -1).all()
            target[:, idx] = hard[j].swapaxes(0, 1)
            source = scores[k, unit, j]
            source[:, idx] += values[j].swapaxes(0, 1)/2
            if j in (0, 3):
                start = 0 if j == 0 else len(LEVELS)
                ref = oracle[d, unit, k, start:start+len(LEVELS)]
                np.testing.assert_array_equal(target[:, idx], ref[:, idx])
                checked += hard[j].size
        worst = max(worst, err)
        if unit == 1 and k == len(SEEDS)-1:
            print(mode, "complete", turn+1, "/ 6; original predictions matched", checked, flush=True)
    assert pred.min() >= 0 and checked == oracle.size
    np.testing.assert_allclose(scores[..., 0], scores[..., 1:].sum(axis=-1), atol=1e-9)
    fit.persist(OUT/f"crossed_{mode}.npz", pred=pred, sources=scores.mean(axis=0),
                source_fields=FIELDS[:4], cells=CELLS, levels=LEVELS, checked=checked,
                seeds=SEEDS, methods=["native", "common_g"], max_probability_error=worst)
    return pred, scores


def difference(values):
    # Input [..., method, cell, h]. Output [..., comparison].
    gain = values[..., LEVELS.index(83)] - values[..., LEVELS.index(0)]
    return (gain[..., 0, :] - gain[..., 1, :]) @ COEF.T


def summaries(mode, dev, pred, values):
    people, w = draws(dev)
    pi = np.searchsorted(people, dev.person)
    y = dev.class_id.to_numpy()
    target = np.repeat(y, 2)
    shape = pred.shape
    flat = pred.reshape(*shape[:-2], -1)
    f = macro(target, flat).mean(axis=0)
    boot = np.zeros((len(w), 2, 4, len(LEVELS)))
    for p in flat:
        b, _ = score_weighted(target, np.repeat(pi, 2), w, p)
        boot += b.mean(axis=1)/2
    np.testing.assert_allclose(boot[0], f.mean(axis=0), atol=1e-10)
    outputs = [("macro_f1", f, boot)]
    for i, field in enumerate(FIELDS[:4]):
        prob = values[..., i]
        by_seed = np.mean([prob[..., y == k].mean(axis=-1) for k in range(K)], axis=0)
        wt = np.zeros_like(boot)
        for k in range(K):
            mask = y == k
            rows = prob.mean(axis=0)[..., mask].reshape(-1, mask.sum())
            mult = w[:, pi[mask]].astype(float)
            combined = (mult @ rows.T)/np.maximum(1, mult.sum(axis=1, keepdims=True))
            wt += combined.reshape(wt.shape)/K
        np.testing.assert_allclose(wt[0], by_seed.mean(axis=0), atol=1e-9)
        outputs.append((field, by_seed, wt))

    rows, stats = [], []
    for metric, seeds, grouped in outputs:
        mean = seeds.mean(axis=0)
        for c, cell in enumerate(CELLS):
            for j, h in enumerate(LEVELS):
                base, common = mean[:, c, j]
                rows.append(dict(mode=mode, metric=metric, cell=cell, h=h, native=base,
                                 common_g=common, gap=base-common))
        point = difference(seeds)
        sims = difference(grouped)
        np.testing.assert_allclose(sims[0], point.mean(axis=0), atol=1e-9)
        sample = sims[1:1+DRAWS]
        radius = np.quantile(np.abs(sample[:, :3]-sims[0, :3]).max(axis=1), .95)
        for j, name in enumerate(CONTRASTS):
            q = sims[0, j]
            width = radius if j < 3 and metric == "macro_f1" and mode == "trees128" else np.nan
            lo, hi = np.quantile(sample[:, j], [.025, .975])
            stats.append(dict(mode=mode, metric=metric, contrast=name, estimate=q,
                              p025=lo, p975=hi, simultaneous_low=q-width, simultaneous_high=q+width,
                              positive_seeds=(point[:, j] > 1e-10).sum(),
                              negative_seeds=(point[:, j] < -1e-10).sum(),
                              delete_min=sims[1+DRAWS:, j].min(), delete_max=sims[1+DRAWS:, j].max()))
    correct = 100*(pred == y[:, None]).mean(axis=(0, 1, -1))
    individual = []
    for by in ("person", "platform", "label"):
        for group, idx in dev.groupby(by).indices.items():
            points = difference(correct[..., idx].mean(axis=-1))
            individual.append(dict(mode=mode, group=by, value=group, recordings=len(idx),
                                   **dict(zip(CONTRASTS, points))))
    return rows, stats, individual


def main(cache, jobs):
    dev = meta("dev")
    out, stats, groups = [], [], []
    with ProcessPoolExecutor(max_workers=jobs, initializer=init, initargs=(cache/PRIVATE,)) as pool:
        for mode, midx, dim in DESIGNS:
            pred, scores = recover(pool, mode, midx, dim, dev)
            a, b, c = summaries(mode, dev, pred, scores)
            out.extend(a)
            stats.extend(b)
            groups.extend(c)
    save(pd.DataFrame(out), "diagnostics/crossed_cells.csv")
    save(pd.DataFrame(stats), "diagnostics/crossed_contrasts.csv")
    save(pd.DataFrame(groups), "diagnostics/crossed_accuracy.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    opts = parser.parse_args()
    with threadpool_limits(limits=2):
        main(opts.cache, opts.jobs)
