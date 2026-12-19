"""Paired resampling for model selection. Each weight belongs to one participant, across all roles."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from design import (HERE, K, PANELS, MODES, METHODS, SEEDS, VIEWS, DRAWS, weights, meta, save)
from select_model import read_panel, policies, best


def draws(dev):
    people, b = weights(dev)
    delete_one = 1 - np.eye(len(people), dtype=np.int16)
    w = np.vstack([np.ones(len(people), np.int16), b, delete_one]).astype(np.float32)
    return people, w


def support(y, pi, n):
    return np.bincount(pi * K + y, minlength=n*K).reshape(n, K).astype(np.float32)


def counts(y, pi, n, p):
    # Classwise predicted and correct totals suffice for recomputing F1.
    # p is (number of predictors, targets). Output (person, predictor, 2, class).
    off = n*K*np.arange(len(p), dtype=np.int32)[:, None]
    idx = off + (pi * K).astype(np.int32) + p
    hist = [np.bincount(key, minlength=len(p)*n*K).reshape(len(p), n, K)
            for key in (idx.ravel(), idx[p == y])]
    return np.stack(hist, axis=2).transpose(1, 0, 2, 3).astype(np.float32)


def as_f1(wcounts, actual):
    den = wcounts[..., 0, :] + actual[:, None, :]
    return (200 * wcounts[..., 1, :].astype(np.float64) / np.maximum(1, den)).mean(axis=-1)


def score_weighted(y, pi, w, pred):
    flat = pred.reshape(-1, len(y))
    actual = w @ support(y, pi, w.shape[1])
    out = np.empty((len(w), len(flat)))
    for start in range(0, len(flat), 128):
        p = flat[start:start+128]
        hist = counts(y, pi, w.shape[1], p)
        c = (w @ np.ascontiguousarray(hist).reshape(w.shape[1], -1)).reshape(len(w), len(p), 2, K)
        out[:, start:start+len(p)] = as_f1(c, actual)
    return out.reshape((len(w),) + pred.shape[:-1]), (actual == 0).sum(axis=1)


def argmax_policies(score, panel):
    # Last dimensions are model, preprocessing, validation view.
    take = []
    for name, view, candidates in policies():
        ids = [3*m+u for m, u in candidates]
        if view is None:
            take.append(np.full(len(score), ids[0], dtype=np.int8))
        else:
            value = np.stack([score[:, m, u, VIEWS.index(view)] for m, u in candidates], axis=-1)
            take.append(np.array(ids, np.int8)[best(value)])
    chosen = np.column_stack(take)
    return chosen


def short_name(idx):
    return MODES[idx//3] + "/" + METHODS[idx%3]


def analyze(dev, panel, people, w, initial):
    t0 = time.monotonic()
    subset, p, _ = read_panel(dev, panel)
    y = np.repeat(subset.class_id.to_numpy(), 2)
    pi = np.repeat(np.searchsorted(people, subset.person), 2)
    scores = np.zeros((len(w), len(MODES), 3, len(VIEWS)))
    for d in (0, 1):
        a, absent = score_weighted(y, pi, w, p[d].reshape(*p[d].shape[:-2], -1))
        scores += a.mean(axis=3)/2
        del a
    np.testing.assert_allclose(scores[0], initial, atol=1e-10, rtol=1e-10)
    selected = argmax_policies(scores, panel)
    print("bootstrap panel", panel, round(time.monotonic()-t0, 1), "s", flush=True)
    return scores, selected, absent


def main():
    dev = meta("dev")
    people, w = draws(dev)
    names = [n for n, *_ in policies()]
    with np.load(HERE / "inner_by_seed.npz") as fit:
        raw = fit["scores"].mean(axis=(1, 4))  # panel, mode, method, view
    with threadpool_limits(limits=3):
        rows = [analyze(dev, panel, people, w, raw[j]) for j, panel in enumerate(PANELS)]
    scores, selected, absent = (np.stack(part) for part in zip(*rows))
    lock = pd.read_csv(HERE / "choices.csv").set_index(["panel", "policy"])
    stat, pairs = [], []
    for j, f in enumerate(PANELS):
        for i, name in enumerate(names):
            baseline = selected[j, 0, i]
            x = lock.loc[f, name]
            assert short_name(baseline) == x["mode"] + "/" + x["method"]
            b = selected[j, 1:1+DRAWS, i]
            loo = selected[j, 1+DRAWS:, i]
            stat.append(dict(panel=f, policy=name, original=short_name(baseline),
                             same=int((b == baseline).sum()), draws=DRAWS,
                             native=(b%3 == 0).sum(), common_g=(b%3 == 1).sum(), rms=(b%3 == 2).sum(),
                             low_capacity=(b//3 == 2).sum(), missing_class=(absent[j, 1:1+DRAWS] > 0).sum(),
                             leave_one_switched=int((loo != baseline).sum()),
                             eligible_people=dev[dev.fold != f].person.nunique()))
        for mode in MODES:
            for family in ("all", "g_rms"):
                for v1, v2 in (("A0", "A83"), ("B0", "A83"), ("D", "A83"), ("A0", "A84")):
                    a, b = (selected[j, 1:1+DRAWS, names.index(f"{mode}/{family}/{v}")] for v in (v1, v2))
                    for src, dst in np.unique(np.column_stack([a, b]), axis=0):
                        pairs.append(dict(panel=f, mode=mode, family=family, policy_from=v1, policy_to=v2,
                                          method_from=METHODS[src%3], method_to=METHODS[dst%3],
                                          draws=int(((a == src) & (b == dst)).sum())))
    save(pd.DataFrame(stat), "selection_stability.csv")
    save(pd.DataFrame(pairs), "selection_switches.csv")
    np.savez_compressed(HERE / "resampling.npz", scores=scores, selected=selected, absent=absent,
                        people=people, weights=w.astype(np.int16), panels=PANELS, policies=names,
                        methods=METHODS, modes=MODES, views=VIEWS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("cache", type=Path, help="Selection resampling reads public predictions only")
    parser.parse_args()
    main()
