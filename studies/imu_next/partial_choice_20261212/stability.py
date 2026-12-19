"""Preprocessing choice versus seed budget, missing-class support and participant influence."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from design import HERE, K, MODES, METHODS, VIEWS, PANELS, SEEDS, FINAL, DRAWS, meta, macro, save
from outer import predictions, route_one, REGIMES, BOOT, LOO
from select_model import best

CHECKS = ("A0", "A83", "B0", "D")
BUDGETS = (1, 5, 10, 20, 30, 40)


def subset_weights():
    # Nested subsets within each of the random orders. One seed and all seeds are enumerated.
    rng = np.random.default_rng(314159)
    ranks = rng.random((DRAWS, len(SEEDS))).argsort(axis=1)
    for n in BUDGETS:
        if n == 1:
            yield n, np.eye(len(SEEDS))
        elif n == len(SEEDS):
            yield n, np.ones((1, len(SEEDS)))/len(SEEDS)
        else:
            yield n, (ranks < n)/n


def values_for_routes(test, p, routes, lookup):
    # routes[sample, panel, policy]. Equal choices give exactly the same stored final predictions.
    codes = np.moveaxis(routes, 1, 2).reshape(-1, routes.shape[1])
    unique, inv = np.unique(codes, axis=0, return_inverse=True)
    new = [row for row in unique if tuple(row) not in lookup]
    y = np.repeat(test.class_id.to_numpy(), 3)
    for offset in range(0, len(new), 32):
        batch = np.stack(new[offset:offset+32])
        pred = route_one(test, p, batch.T)
        score = macro(y, pred.reshape(len(batch), len(FINAL), -1)).mean(axis=1)
        lookup.update((tuple(row), val) for row, val in zip(batch, score))
    return np.array([lookup[tuple(row)] for row in unique])[inv].reshape(len(routes), -1)


def seed_budget(test, p, selected, names):
    with np.load(HERE / "inner_by_seed.npz") as data:
        # (seed, panel, mode, method, view)
        full = data["scores"].mean(axis=1).transpose(3, 0, 1, 2, 4)
    rows, differences = [], []
    lookups = [{}, {}]
    units = np.array([1, 2, 0])
    for n, w in subset_weights():
        agg = (w @ full.reshape(len(SEEDS), -1)).reshape(len(w), *full.shape[1:])
        for m, mode in enumerate(MODES):
            v = agg[:, :, m][:, :, units][:, :, :, [VIEWS.index(s) for s in CHECKS]]
            v = np.moveaxis(v, 2, -1)
            routes = 3*m+units[best(v)]
            ref = selected[:, 0][:, [names.index(f"{mode}/all/{a}") for a in CHECKS]]
            if n == 40:
                np.testing.assert_array_equal(routes[0], ref)
            for r, regime in enumerate(REGIMES):
                sl = slice(0, 1) if r == 0 else slice(1, None)
                sample = routes[:, sl, :]
                value = values_for_routes(test, p[r], sample, lookups[r])
                for j, s in enumerate(CHECKS):
                    choice = sample[:, :, j]
                    score = value[:, j]
                    rows.append(dict(regime=regime, mode=mode, view=s, seeds=n, subsets=len(w),
                                     all_panels_match=np.all(choice == ref[sl, j], axis=1).mean(),
                                     fraction_matching_panels=(choice == ref[sl, j]).mean(),
                                     fraction_native=(choice%3 == 0).mean(), fraction_g=(choice%3 == 1).mean(),
                                     fraction_rms=(choice%3 == 2).mean(), mean_f1=score.mean(),
                                     p025=np.quantile(score, .025), p975=np.quantile(score, .975)))
                for i, j in ((0, 1), (2, 1), (3, 1)):
                    delta = value[:, i]-value[:, j]
                    differences.append(dict(regime=regime, mode=mode, a=CHECKS[i], b=CHECKS[j], seeds=n,
                                            subsets=len(w), mean=delta.mean(), p025=np.quantile(delta, .025),
                                            p975=np.quantile(delta, .975), pos=(delta>1e-10).mean(),
                                            zero=(np.abs(delta)<=1e-10).mean(), neg=(delta < -1e-10).mean()))
    save(pd.DataFrame(rows), "seed_budget.csv")
    save(pd.DataFrame(differences), "seed_budget_differences.csv")


def class_scores(y, pred):
    # pred: policies, seeds, targets. All false positives remain in the denominator.
    out = []
    for c in range(K):
        is_c = pred == c
        total = (y == c).sum() + is_c.sum(axis=-1)
        out.append(200 * is_c[:, :, y == c].sum(axis=-1) / np.maximum(total, 1))
    return np.stack(out, axis=-1).mean(axis=1)


def breakdown(dev, test, p, selected, names):
    support = np.ones(K, bool)
    for f in PANELS[1:]:
        support &= np.isin(np.arange(K), dev[dev.fold != f].class_id.unique())
    c_names = dev.set_index("class_id").label.groupby(level=0).first()
    truth = np.repeat(test.class_id.to_numpy(), 3)
    figures, details, people = [], [], []
    with np.load(HERE / "outer_by_seed.npz") as z:
        actual = z["scores"].mean(axis=-1)
    for r, regime in enumerate(REGIMES):
        route = selected[:1, 0] if r == 0 else selected[1:, 0]
        mix = route_one(test, p[r], route).reshape(len(names), len(FINAL), -1)
        per_class = class_scores(truth, mix)
        np.testing.assert_allclose(per_class.mean(axis=-1), actual[r], atol=1e-10)
        for j, name in enumerate(names):
            figures.append(dict(regime=regime, policy=name, f1=per_class[j].mean(), supported_classes=support.sum(),
                                f1_common_training_support=per_class[j, support].mean()))
            if not name.startswith("trees128/") or "g_rms" in name:
                continue
            for c in range(K):
                idx = test.class_id == c
                details.append(dict(regime=regime, policy=name, label=c_names[c],
                                    always_trainable=int(support[c]), people=test.person[idx].nunique(),
                                    windows=int((truth == c).sum()), f1=per_class[j, c]))
        acc = (mix == truth).mean(axis=1).reshape(len(names), len(test), 3).mean(axis=-1)*100
        for var in ("person", "fold", "platform", "label"):
            for key, idx in test.groupby(var).indices.items():
                for m in MODES:
                    ids = [names.index(f"{m}/all/{s}") for s in CHECKS]
                    ids.extend(names.index(f"{m}/fixed/{u}") for u in METHODS)
                    a0, a83, b0, d, native, g, rms = acc[ids][:, idx].mean(axis=-1)
                    people.append(dict(regime=regime, mode=m, group=var, value=key,
                                       subjects=test.person.iloc[idx].nunique(), records=len(idx),
                                       A0=a0, A83=a83, B0=b0, D=d, L=a0-a83, native=native, common_g=g,
                                       rms=rms, g_minus_native=g-native))
    save(pd.DataFrame(figures), "training_support_f1.csv")
    save(pd.DataFrame(details), "class_f1.csv")
    save(pd.DataFrame(people), "outer_group_accuracy.csv")


def missing_and_reselection(test, selected, names, people, weights):
    actual = test.groupby(["person", "class_id"]).size().unstack(fill_value=0).loc[people]
    complete = np.all(weights[BOOT] @ actual.to_numpy() > 0, axis=1)
    tab, influence = [], []
    with np.load(HERE / "outer_by_seed.npz") as z:
        scores = z["resampled"][:, 1]
    for r, regime in enumerate(REGIMES):
        ix = selected[:1] if r == 0 else selected[1:]
        for m in MODES:
            for x, y in [("A0", "A83"), ("B0", "A83"), ("D", "A83"), ("A0", "g"), ("B0", "g"), ("D", "g")]:
                i, j = [names.index(m+("/fixed/common_g" if name == "g" else "/all/"+name)) for name in (x,y)]
                diff = scores[r, :, i]-scores[r, :, j]
                total_equal = np.all(ix[..., i] == ix[..., j], axis=0)
                for tag, keep in [("all", np.ones(DRAWS, bool)), ("complete", complete), ("missing", ~complete)]:
                    b = diff[BOOT][keep]
                    if len(b):
                        tab.append(dict(regime=regime, mode=m, a=x, b=y, subset=tag, n=len(b),
                                        same_route=total_equal[BOOT][keep].sum(),
                                        p025=np.quantile(b, .025), p975=np.quantile(b, .975),
                                        positive=(b>1e-10).sum(), zero=(abs(b)<=1e-10).sum(), negative=(b < -1e-10).sum()))
                if m == "trees128" and x == "A0" and y == "A83":
                    for n, person in enumerate(people, start=DRAWS+1):
                        influence.append(dict(regime=regime, omitted=person, L=diff[n],
                                              A0="|".join(METHODS[u%3] for u in ix[:, n, i]),
                                              A83="|".join(METHODS[u%3] for u in ix[:, n, j])))
    save(pd.DataFrame(tab), "resampling_support.csv")
    save(pd.DataFrame(influence), "delete_person.csv")


def task_metrics(dev, test, p, selected, names):
    """Compare to the training-set majority and reduce the three correlated windows to one vote."""
    y = test.class_id.to_numpy().astype(np.int32)
    per_person = 1./test.groupby("person").person.transform("size").to_numpy()
    rows = []
    for i, regime in enumerate(REGIMES):
        route = selected[:1, 0] if i == 0 else selected[1:, 0]
        routed = route_one(test, p[i], route)
        majority = np.full((1, len(test), 3), -1, np.int8)
        for f in ([-1] if i == 0 else PANELS[1:]):
            train = dev[dev.fold != f]
            cls = np.bincount(train.class_id, minlength=K).argmax()
            majority[:, ((test.fold == f) | (f == -1)).to_numpy()] = cls
        assert majority.min() >= 0
        options = [(n, z) for n, z in zip(names, routed)
                   if n.split("/")[1:] in (["all","A0"], ["all","A83"], ["all","B0"], ["all","D"],
                                          ["fixed","common_g"], ["fixed","native"], ["fixed","rms"])]
        for policy, z in [("training_majority", majority)]+options:
            a, b, c = (z[:, :, slot] for slot in range(3))
            # If first and last differ, the middle label is either the plurality or the tie rule.
            vote = np.where(a == c, a, b)
            ties = ((a != b) & (a != c) & (b != c)).mean()
            raw = z.reshape(len(z), -1)
            for unit, pred in (("windows", raw), ("person_weighted", raw), ("first", a), ("center", b),
                               ("last", c), ("record_vote", vote)):
                count = pred.shape[-1]//len(y)
                truth = np.repeat(y, count)
                w = np.repeat(per_person, count) if unit == "person_weighted" else np.ones(len(truth))
                cm = np.stack([np.bincount(K*truth+v, weights=w, minlength=K*K).reshape(K, K)
                               for v in pred])
                tp = np.diagonal(cm, axis1=1, axis2=2)
                f1 = 200*tp/(cm.sum(1)+cm.sum(2))
                rows.append(dict(regime=regime, policy=policy, scoring=unit, targets=len(truth),
                                 f1=f1.mean(), accuracy=100*tp.sum(1).mean()/w.sum(),
                                 balanced_accuracy=(100*tp/cm.sum(2)).mean(),
                                 tie_fraction=ties if unit == "record_vote" else np.nan))
    save(pd.DataFrame(rows), "task_metrics.csv")


def main():
    dev, test = meta("dev"), meta("locked")
    p, _ = predictions(test)
    with np.load(HERE/"resampling.npz") as z:
        selected, names, people, weights = z["selected"], z["policies"].tolist(), z["people"], z["weights"]
    seed_budget(test, p, selected, names)
    breakdown(dev, test, p, selected, names)
    missing_and_reselection(test, selected, names, people, weights)
    task_metrics(dev, test, p, selected, names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--balanced", action="store_true")
    parser.parse_args()
    with threadpool_limits(limits=2):
        main()
