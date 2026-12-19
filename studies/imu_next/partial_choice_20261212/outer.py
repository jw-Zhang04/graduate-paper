"""Route locked predictions; resample people with and without redoing the inner argmax."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bootstrap import counts, support, as_f1, short_name, draws
from design import HERE, K, MODES, METHODS, PANELS, FINAL, DRAWS, meta, macro, save
from fit import key
from select_model import policies

REGIMES = ("known", "unseen")
BOOT = slice(1, DRAWS+1)
LOO = slice(DRAWS+1, None)


def predictions(test):
    dest = np.full((2, len(MODES)*3, len(FINAL), len(test), 3), -1, np.int8)
    training = []
    for panel in PANELS:
        mask = (test.fold.to_numpy() == panel) | (panel == -1)
        out = dest[int(panel >= 0)]
        with np.load(key("outer", panel)) as data:
            idx = data["idx"]
            np.testing.assert_array_equal(idx, np.flatnonzero(mask))
            np.testing.assert_array_equal(data["seeds"], FINAL)
            assert (out[..., idx, :] == -1).all()
            out[..., idx, :] = data["pred"].reshape(len(MODES)*3, len(FINAL), len(idx), 3)
            for m, mode in enumerate(MODES):
                for u, method in enumerate(METHODS):
                    training.append(dict(panel=panel, mode=mode, method=method,
                                         train_f1=data["train"][m, u].mean()))
    assert 0 <= dest.min() <= dest.max() < K
    return dest, pd.DataFrame(training)


def route_one(test, p, route):
    # route is (panels, policies); panels are either -1 only, or five mutually exclusive folds.
    dest = np.full((route.shape[1], p.shape[1], len(test), 3), -1, np.int8)
    for f in range(len(route)):
        mask = np.ones(len(test), bool) if len(route) == 1 else test.fold.to_numpy() == f
        dest[:, :, mask, :] = p[route[f]][:, :, mask, :]
    assert dest.min() >= 0
    return dest


def grouped(test, p, people, w, routes):
    # methods sum over training seeds only after scoring pooled, weighted test windows.
    y = np.repeat(test.class_id.to_numpy(), 3)
    pi = np.repeat(np.searchsorted(people, test.person), 3)
    hist = counts(y, pi, len(people), p.reshape(-1, len(y)))
    hist = np.ascontiguousarray(hist).reshape(len(people), -1)
    actual = w @ support(y, pi, len(people))
    groups = test.drop_duplicates("person").sort_values("person")
    np.testing.assert_array_equal(groups.person.to_numpy(), people)
    folds = groups.fold.to_numpy()
    values = np.empty((2, len(w), routes.shape[-1]))
    for first in range(0, len(w), 64):
        sl = slice(first, first+64)
        chunk = w[sl]
        dim = len(chunk)
        fixed = np.broadcast_to(routes[:, :1], (len(routes), dim, routes.shape[-1]))
        totals = np.zeros((2, dim, routes.shape[-1], p.shape[1], 2, K), np.float32)
        for f in range(len(routes)):
            use = (folds == f) | (len(routes) == 1)
            pooled = (chunk[:, use] @ hist[use]).reshape(dim, p.shape[0], p.shape[1], 2, K)
            totals[0] += pooled[np.arange(dim)[:, None], fixed[f]]
            totals[1] += pooled[np.arange(dim)[:, None], routes[f, sl]]
        for i in (0, 1):
            score = as_f1(totals[i].reshape(dim, -1, 2, K), actual[sl])
            values[i, sl] = score.reshape(dim, routes.shape[-1], p.shape[1]).mean(axis=-1)
    assert np.allclose(values[0, 0], values[1, 0])
    return values, (actual == 0).sum(axis=1)


def comparisons():
    for m in MODES:
        for family in ("all", "g_rms"):
            name = m+"/"+family+"/"
            for a, b in [("A0", "A83"), ("A0", "A84"), ("B0", "A83"), ("D", "A83"),
                         ("B0", "A0"), ("D", "B0"), ("A0", "A36"), ("A0", "A52")]:
                yield name+a, name+b
            for a in ("A0", "A83", "A84", "B0", "D"):
                yield name+a, m+"/fixed/common_g"
        yield m+"/fixed/common_g", m+"/fixed/native"
        yield m+"/fixed/rms", m+"/fixed/common_g"
    for v in ("B0", "D"):
        for baseline in ("trees128/all/"+v, "trees128/fixed/common_g", "leaf5/all/"+v):
            yield "capacity/all/"+v, baseline
    for unit in METHODS:
        for mode in MODES[1:]:
            yield mode+"/fixed/"+unit, "trees128/fixed/"+unit


def contrast(regime, names, routes, values, by_seed):
    rows = []
    for a, b in comparisons():
        i, j = names.index(a), names.index(b)
        paired = by_seed[i] - by_seed[j]
        delta = values[:, :, i] - values[:, :, j]
        same = np.all(routes[..., i] == routes[..., j], axis=0)
        assert np.all(np.abs(delta[1, same]) < 1e-10)
        if same[0]:
            assert np.all(np.abs(delta[0]) < 1e-10)
        fixed, adaptive = delta[:, BOOT]
        u = delta[1, LOO]
        rows.append(dict(regime=regime, a=a, b=b, difference=paired.mean(), seed_sd=paired.std(ddof=1),
                         first20=paired[:20].mean(), last20=paired[20:].mean(),
                         seeds_positive=(paired > 1e-10).sum(), seeds_negative=(paired < -1e-10).sum(),
                         same_panels=(routes[:, 0, i] == routes[:, 0, j]).sum(), n_panels=len(routes),
                         same_all=same[BOOT].sum(), fixed_p025=np.quantile(fixed, .025),
                         fixed_p975=np.quantile(fixed, .975), reselect_p025=np.quantile(adaptive, .025),
                         reselect_p975=np.quantile(adaptive, .975),
                         neg=(adaptive < -1e-10).sum(), zero=(np.abs(adaptive) <= 1e-10).sum(),
                         pos=(adaptive > 1e-10).sum(), draws=DRAWS, delete_min=u.min(), delete_max=u.max()))
    return rows


def subgroups(test, chosen, names, regime):
    masks = dict(all=np.ones(len(test), bool), later_all=test.later_all == 1,
                 different_bout=test.different_bout == 1, hour_apart=test.hour_apart == 1,
                 different_lat=test.different_lat == 1, single_rule=test.multi_rule == 0,
                 no_prior_proxy=test.prior_proxy == 0, android=test.platform == "android",
                 iphone=test.platform == "iphone")
    rows = []
    for label, mask in masks.items():
        subset = test[mask]
        truth = np.repeat(subset.class_id.to_numpy(), 3)
        p = chosen[:, :, np.asarray(mask), :].reshape(len(names), len(FINAL), -1)
        # All subsets retain K=15. Also report mean over truth-supported classes.
        general = macro(truth, p)
        accuracy = 100 * (p == truth).mean(axis=-1)
        k = subset.class_id.nunique()
        for i, name in enumerate(names):
            rows.append(dict(regime=regime, subset=label, policy=name, people=subset.person.nunique(),
                             records=len(subset), classes=k, f1=general[i].mean(),
                             supported_f1=general[i].mean()*K/k, accuracy=accuracy[i].mean()))
    return rows


def main():
    test = meta("locked")
    pred, training = predictions(test)
    names = [n for n, *_ in policies()]
    people, w = draws(meta("dev"))
    with np.load(HERE / "resampling.npz") as arrays:
        np.testing.assert_array_equal(arrays["people"], people)
        np.testing.assert_array_equal(arrays["weights"], w)
        np.testing.assert_array_equal(arrays["policies"], names)
        selection = arrays["selected"]
    y = np.repeat(test.class_id.to_numpy(), 3)
    results, comparisons_out, details, seeds, scores = [], [], [], [], []
    for r, regime in enumerate(REGIMES):
        routes = selection[:1] if r == 0 else selection[1:]
        chosen = route_one(test, pred[r], routes[:, 0])
        per_seed = macro(y, chosen.reshape(len(names), len(FINAL), -1))
        values, omissions = grouped(test, pred[r], people, w, routes)
        np.testing.assert_allclose(per_seed.mean(axis=1), values[0, 0], rtol=1e-10)
        accuracy = 100*(chosen.reshape(len(names), len(FINAL), -1) == y).mean(axis=-1)
        for i, name in enumerate(names):
            x, b = per_seed[i], values[1, BOOT, i]
            results.append(dict(regime=regime, policy=name,
                                chosen="|".join(short_name(k) for k in routes[:, 0, i]),
                                f1=x.mean(), seed_sd=x.std(ddof=1), first20=x[:20].mean(), last20=x[20:].mean(),
                                accuracy=accuracy[i].mean(), reselect_p025=np.quantile(b, .025),
                                reselect_p975=np.quantile(b, .975), missing_class=(omissions[BOOT] > 0).sum()))
        comparisons_out.extend(contrast(regime, names, routes, values, per_seed))
        details.extend(subgroups(test, chosen, names, regime))
        seeds.append(per_seed)
        scores.append(values)
        print("Final evaluation", regime, "complete", flush=True)
    save(pd.DataFrame(results), "outer_scores.csv")
    save(pd.DataFrame(comparisons_out), "outer_contrasts.csv")
    save(pd.DataFrame(details), "outer_subsets.csv")
    save(training, "outer_training.csv")
    np.savez_compressed(HERE / "outer_by_seed.npz", regimes=REGIMES, policies=names,
                        seeds=FINAL, scores=np.stack(seeds), resampled=np.stack(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("cache", type=Path)
    parser.parse_args()
    with threadpool_limits(limits=3):
        main()
