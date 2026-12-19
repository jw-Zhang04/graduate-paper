"""Exploratory regularized models with separate train-only standardization and clean validation."""
import argparse
from itertools import combinations
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import fit
from bootstrap import draws, score_weighted
from design import (HERE, PRIVATE, K, VIEWS, METHODS, FOLDS, PANELS, DRAWS,
                    macro, layout, meta, save)
from outer import grouped, route_one, REGIMES, BOOT
from probability import OUT, individual, by_class, frame, contrasts
from select_model import best

MODELS = ("early", "additive", "motion", "context")
CHECK = ("A0", "A83", "B0", "D")


def predict(x, y, target):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=.01, class_weight="balanced", solver="lbfgs",
                                                 multi_class="multinomial", max_iter=3000, tol=1e-5))
        model.fit(x, y)
    assert np.max(model[-1].n_iter_) < 3000
    out = np.zeros((len(x)+len(target), K))
    out[:, model.classes_.astype(int)] = model.predict_proba(np.vstack([x, target]))
    return out


def evaluate(stage, panel, turn):
    preds = []
    for u in range(3):
        x, y, val = fit.inputs(stage, panel, turn, u)
        if u == 0:
            context = predict(x[:, 66:], y, val[:, 66:])
            x0, val0 = x[:, 66:], val[:, 66:]
        else:
            assert np.array_equal(x0, x[:, 66:]) and np.array_equal(val0, val[:, 66:])
        motion = predict(x[:, :66], y, val[:, :66])
        early = predict(x, y, val)
        preds.append(np.stack([early, (motion+context)/2, motion, context]))
    prob = np.stack(preds, axis=1)
    np.testing.assert_allclose(prob[1, 0]-prob[1, 1], (prob[2, 0]-prob[2, 1])/2, atol=1e-13)
    return prob[:, :, len(y):], macro(y, prob[:, :, :len(y)].argmax(axis=-1))


def role_predictions(panel):
    eligible = np.flatnonzero(fit.PARTITION != panel)
    rev = np.full(len(fit.PARTITION), -1)
    rev[eligible] = np.arange(len(eligible))
    pred = np.full((2, len(MODELS), 3, 10, len(eligible), 2, K), np.nan)
    scores = []
    for turn in range(6):
        d, r = divmod(turn, 3)
        rows = fit.GROUPS[d, r]
        _, a, b = layout(rows[fit.PARTITION[rows[:, 0]] != panel])
        p, train = evaluate("roles", panel, turn)
        scores.append(train)
        p = p.reshape(len(MODELS), 3, 2, len(a), 5, 2, K)
        for side, idx in enumerate((a, b)):
            out = pred[d, :, :, side*5:(side+1)*5]
            assert (rev[idx] >= 0).all()
            out[:, :, :, rev[idx], :, :] = p[:, :, side].swapaxes(2, 3)
    assert np.isfinite(pred).all()
    # Motion alone is exactly invariant to a shift of the audio segment.
    for sl in (slice(0, 5), slice(5, 10)):
        x = pred[:, 2, :, sl]
        np.testing.assert_allclose(x - x[:, :, :1], 0, atol=1e-14)
    return pred, np.mean(scores, axis=0), eligible


def validate_probabilities(prob, y):
    p = prob.reshape(*prob.shape[:4], -1, K)
    soft = by_class(individual(p, y), y).mean(axis=0)
    f1 = np.mean([macro(y, d.argmax(-1)) for d in p], axis=0)
    gap = soft[1, 0, :, 0] - soft[1, 1, :, 0]
    for seq in np.split(gap, 2):
        np.testing.assert_allclose(seq, seq[0], atol=1e-10)
    save(pd.concat([frame(name, soft[m:m+1], f1[m:m+1]) for m, name in enumerate(MODELS)]),
         "diagnostics/linear_probability.csv")
    save(pd.concat([contrasts(name, soft[m:m+1], f1[m:m+1]) for m, name in enumerate(MODELS)]),
         "diagnostics/linear_changes.csv")


def policies():
    for m, name in enumerate(MODELS):
        if name != "context":
            for v in CHECK:
                yield name+"/"+v, m, v
        yield name+"/g", m, None


def select(score):
    # (draw, model, method, view)
    out = []
    for _, m, v in policies():
        if v is None:
            u = np.ones(len(score), int)
        else:
            x = score[:, m, :, VIEWS.index(v)]
            u = np.array([1, 2, 0])[best(x[:, [1, 2, 0]])]
        out.append(3*m + u)
    return np.stack(out, axis=1).astype(np.int8)


def inner(dev):
    people, w = draws(dev)
    sub = {}
    for n in (1, 2):
        for pair in combinations(FOLDS, n):
            val = np.isin(fit.PARTITION, pair)
            p, _ = evaluate("subject", pair, 0)
            sub[pair] = (np.flatnonzero(val), p.argmax(-1).reshape(len(MODELS), 3, -1, 2).astype(np.int8))
    out, scores, pred_out, decision, summary = [], [], {}, [], []
    for panel in PANELS:
        prob, train, eligible = role_predictions(panel)
        y = np.repeat(fit.Y[eligible], 2)
        if panel == -1:
            validate_probabilities(prob, y)
        h = prob.argmax(axis=-1).astype(np.int8)
        d = np.full((len(MODELS), 3, len(dev), 2), -1, np.int8)
        for g in FOLDS:
            if g == panel:
                continue
            idx, q = sub[(g,) if panel == -1 else tuple(sorted((panel, g)))]
            keep = fit.PARTITION[idx] == g
            d[:, :, idx[keep], :] = q[:, :, keep, :]
        target = d[:, :, eligible, :]
        assert target.min() >= 0
        p = np.concatenate((h, np.broadcast_to(target[None, :, :, None], h.shape[:3]+(1,len(eligible),2))), axis=3)
        pred_out[f"panel{panel}"] = p
        pi = np.repeat(np.searchsorted(people, dev.person.to_numpy()[eligible]), 2)
        detail, _ = score_weighted(y, pi, w, p.reshape(*p.shape[:4], -1))
        sc = detail.mean(axis=1)
        decisions = select(sc)
        decision.append(decisions)
        scores.append(sc)
        for m, name in enumerate(MODELS):
            for u, unit in enumerate(METHODS):
                for v, view in enumerate(VIEWS):
                    summary.append(dict(panel=panel, learner=name, method=unit, view=view,
                                        role_train=train[m, u], f1=sc[0, m, u, v]))
        for j, (policy, m, v) in enumerate(policies()):
            chosen = decisions[0, j]
            out.append(dict(panel=panel, policy=policy, method=METHODS[chosen%3] if m < 3 else "context",
                            code=chosen, same=(decisions[BOOT, j] == chosen).sum(), draws=DRAWS))
        print("Linear development", panel, flush=True)
    table = pd.DataFrame(out)
    if (OUT / "linear_choices.csv").exists():
        pd.testing.assert_frame_equal(pd.read_csv(OUT / "linear_choices.csv"), table, check_dtype=False, check_exact=True)
    save(table, "diagnostics/linear_choices.csv")
    save(pd.DataFrame(summary), "diagnostics/linear_inner.csv")
    fit.persist(OUT / "linear_dev.npz", scores=np.stack(scores), routes=np.stack(decision),
                panels=PANELS, policies=[n for n, *_ in policies()], **pred_out)


def outer(dev):
    assert all((root / "choices.csv").exists() for root in (HERE, HERE/"balanced"))
    test = meta("locked")
    truth = np.repeat(test.class_id.to_numpy(), 3)
    people, w = draws(dev)
    lock = pd.read_csv(OUT / "linear_choices.csv")
    names = [n for n, *_ in policies()]
    with np.load(OUT / "linear_dev.npz") as old:
        routes = old["routes"]
        np.testing.assert_array_equal(old["policies"], names)
        np.testing.assert_array_equal(np.stack([select(s) for s in old["scores"]]), routes)
        np.testing.assert_array_equal(routes[:, 0].ravel(), lock.code)
        assert list(lock.policy) == names*len(PANELS)
    probs = np.full((2, len(MODELS)*3, len(test), 3, K), np.nan)
    for f in PANELS:
        p, _ = evaluate("outer", f, 0)
        mask = (test.fold.to_numpy() == f) | (f == -1)
        dest = probs[int(f >= 0)]
        dest[:, mask] = p.reshape(-1, mask.sum(), 3, K)
    assert np.isfinite(probs).all()
    p = probs.argmax(axis=-1).astype(np.int8)[:, :, None]
    rows, comparisons = [], []
    for i, regime in enumerate(REGIMES):
        chosen = routes[:1] if i == 0 else routes[1:]
        code = chosen[:, 0]
        final = route_one(test, p[i], code).reshape(len(names), -1)
        scores = macro(truth, final)
        acc = 100 * (final == truth).mean(axis=1)
        all_scores, _ = grouped(test, p[i], people, w, chosen)
        np.testing.assert_allclose(all_scores[1, 0], scores, atol=1e-10)
        for j, name in enumerate(names):
            units = "|".join(METHODS[u%3] if u//3 < 3 else "context" for u in code[:, j])
            rows.append(dict(regime=regime, policy=name, chosen=units, f1=scores[j], accuracy=acc[j]))
        pairs = [(n+"/"+a, n+"/"+b) for n in MODELS[:3]
                 for a, b in (("A0", "A83"), ("B0", "A83"), ("D", "A83"), ("B0", "g"), ("D", "g"))]
        pairs.extend([("early/g", "motion/g"), ("additive/g", "motion/g"), ("additive/g", "early/g")])
        for x, z in pairs:
            j, k = names.index(x), names.index(z)
            b = all_scores[1, BOOT, j] - all_scores[1, BOOT, k]
            comparisons.append(dict(regime=regime, a=x, b=z, difference=scores[j]-scores[k],
                                    p025=np.quantile(b, .025), p975=np.quantile(b, .975),
                                    neg=(b < -1e-10).sum(), zero=(abs(b) <= 1e-10).sum(),
                                    pos=(b > 1e-10).sum()))
    save(pd.DataFrame(rows), "diagnostics/linear_outer.csv")
    save(pd.DataFrame(comparisons), "diagnostics/linear_contrasts.csv")
    fit.persist(OUT / "linear_held.npz", probabilities=probs.astype(np.float32), pred=p, regimes=REGIMES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("stage", choices=["inner", "outer"])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        fit.initialize(args.cache / PRIVATE, args.stage)
        (inner if args.stage == "inner" else outer)(meta("dev"))
