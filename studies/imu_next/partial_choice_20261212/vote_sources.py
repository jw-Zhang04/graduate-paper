"""Exact training-window weights for validation probabilities of the primary ExtraTrees."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

import fit
from design import HERE, K, PRIVATE, SEEDS, METHODS, VIEWS, meta, layout, save, weights
from probability import OUT

FIELDS = ("truth", "center", "background", "other_people", "wrong", "same_person_any_class",
          "center_only", "center_in_leaf")


def graph(model, x, y, test, group):
    nt = len(model.estimators_)
    edges = np.cumsum([0]+[tree.tree_.node_count for tree in model.estimators_])
    leaf = model.apply(np.vstack([x, test])) + edges[:-1]
    train_leaf = leaf[:len(y)].ravel()
    val_leaf = leaf[len(y):].ravel()
    w = np.repeat(compute_sample_weight("balanced", y), nt)
    total = np.bincount(train_leaf, weights=w, minlength=edges[-1])
    assert (total[val_leaf] > 0).all()
    q = csr_matrix((w / total[train_leaf], train_leaf, np.arange(len(y)+1)*nt),
                   shape=(len(y), edges[-1]))
    z = csr_matrix((np.full(len(val_leaf), 1./nt), val_leaf, np.arange(len(test)+1)*nt),
                   shape=(len(test), edges[-1]))
    matrix = z @ q.T
    np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1., rtol=0, atol=2e-12)
    # Check purity from the actual labels of every training row reaching a leaf.
    by_leaf = np.full(edges[-1], -1, np.int8)
    by_leaf[train_leaf] = np.repeat(y, nt)
    assert np.array_equal(by_leaf[train_leaf], np.repeat(y, nt))
    assert np.all(by_leaf[val_leaf] >= 0)
    vote_id = np.repeat(K*np.arange(len(test)), nt)+by_leaf[val_leaf]
    exact = np.bincount(vote_id, minlength=len(test)*K).reshape(len(test), K)/nt
    center = leaf[4*group] == leaf[len(y):]
    count = np.bincount(train_leaf, minlength=edges[-1])[leaf[len(y):]]
    single = (center & (count == 1)).mean(axis=1)
    return matrix, exact, single, center.mean(axis=1)


def explain(model, x, y, subject, test, truth, group):
    w, exact, single, hit = graph(model, x, y, test, group)
    prob = w @ np.eye(K)[y]
    reference = model.predict_proba(test)
    # Integer tree counts avoid tie-breaking artifacts from summing per-row fractions.
    np.testing.assert_array_equal(exact, reference)
    np.testing.assert_array_equal(np.rint(prob*len(model.estimators_))/len(model.estimators_), reference)
    err = np.max(np.abs(prob-reference))
    assert err < 2e-12
    # Equivalent summation orders can break numerical ties differently.
    choice = prob.argmax(1)
    discrepant = choice != reference.argmax(1)
    assert np.all(reference.max(axis=1) == reference[np.arange(len(test)), choice])
    tied = np.sum(reference == reference.max(axis=1, keepdims=True), axis=1) > 1
    assert np.all(~discrepant | tied)
    m = w.tocoo()
    right = y[m.col] == truth[m.row]
    same_group = m.col//4 == group[m.row]
    same_person = subject[m.col] == subject[4*group[m.row]]
    assert np.array_equal(right & same_person, same_group)

    def add(mask):
        return np.bincount(m.row[mask], weights=m.data[mask], minlength=len(test))

    c = add(same_group & (m.col%4 == 0))
    bg = add(same_group & (m.col%4 != 0))
    other = add(right & ~same_person)
    wrong = add(~right)
    true = reference[np.arange(len(test)), truth]
    np.testing.assert_allclose(c+bg+other, true, atol=2e-12)
    np.testing.assert_allclose(wrong+true, 1, atol=2e-12)
    assert np.all(single <= c+1e-12) and np.all(c <= hit+1e-12)
    return (np.stack([true, c, bg, other, wrong, add(same_person), single, hit], axis=-1)*100,
            exact.argmax(1), err, int(discrepant.sum()), int(tied.sum()))


def recover(cache, dev):
    fit.initialize(cache / PRIVATE, "inner")
    with np.load(fit.key("roles", -1)) as saved:
        hard = saved["pred"][:, 0, :2]
    scores = np.zeros((len(SEEDS), 2, len(dev), 10, len(FIELDS)))
    errors, ties, tied_rows = [], 0, 0
    who = dev.person.to_numpy()
    for turn in range(6):
        d, r = divmod(turn, 3)
        train, a, b = layout(fit.GROUPS[d, r])
        groups = np.repeat(np.tile(np.arange(len(a)), 2), 10)
        truth = np.repeat(fit.Y[np.r_[a, b]], 10)
        for u in range(2):
            x, y, test = fit.inputs("roles", -1, turn, u)
            assert np.array_equal(y[4*groups], truth)
            assert np.array_equal(who[train//3][4*groups], np.repeat(who[np.r_[a, b]], 10))
            for k, seed in enumerate(SEEDS):
                model = fit.forest(seed, 1).fit(x, y)
                values, pred, err, changed, total = explain(model, x, y, who[train//3], test, truth, groups)
                errors.append(err)
                ties += changed
                tied_rows += total
                preds = pred.reshape(2, len(a), 5, 2)
                values = values.reshape(2, len(a), 5, 2, len(FIELDS))
                for side, idx in enumerate((a, b)):
                    sl = slice(5*side, 5*side+5)
                    ref = hard[d, u, k, sl]
                    np.testing.assert_array_equal(ref[:, idx], preds[side].swapaxes(0, 1))
                    scores[k, u, idx, sl] += values[side].mean(axis=2)/2
        print("Source attribution", turn+1, "of 6, worst probability error", max(errors), flush=True)
    np.testing.assert_allclose(scores[..., 0]+scores[..., 4], 100, atol=1e-9)
    fit.persist(OUT/"source_weights.npz", mean_per_record=scores.astype(np.float32),
                fields=FIELDS, seeds=SEEDS, methods=METHODS[:2], views=VIEWS[:-1],
                checked=hard.size, largest_error=max(errors), changed_numerical_ties=ties,
                exact_tied_rows=tied_rows, exact_vote_mismatches=0)
    return scores


def change(x):
    # ..., method, view, component
    gap = x[..., 0, :, :]-x[..., 1, :, :]
    a, b = gap[..., 3, :]-gap[..., 0, :], gap[..., 8, :]-gap[..., 5, :]
    return np.stack([a, b, a-b], axis=-2)


def summarize(scores, dev):
    y = dev.class_id.to_numpy()
    macro = np.mean([scores[:, :, y == c].mean(axis=2) for c in range(K)], axis=0)
    with np.load(OUT/"probability_by_seed.npz") as src:
        previous = src["truth_by_class"].mean(axis=0)[:2, :, :, 0].transpose(1, 0, 2)
        np.testing.assert_allclose(macro[..., 0], previous, atol=1e-5, rtol=0)
    rows = []
    for u, method in enumerate(METHODS[:2]):
        for v, view in enumerate(VIEWS[:-1]):
            rows.append(dict(method=method, view=view, **dict(zip(FIELDS, macro[:, u, v].mean(axis=0)))))
    save(pd.DataFrame(rows), "diagnostics/vote_means.csv")
    people, boot = weights(dev)
    pi = np.searchsorted(people, dev.person)
    values = change(scores.transpose(0, 2, 1, 3, 4).mean(axis=0))
    weighted = np.zeros((len(boot), 3, len(FIELDS)))
    for c in range(K):
        take = y == c
        wc = boot[:, pi[take]].astype(float)
        m = wc @ values[take].reshape(take.sum(), -1) / np.maximum(1, wc.sum(axis=1, keepdims=True))
        weighted += m.reshape(weighted.shape)/K
    per_seed = change(macro)
    np.testing.assert_allclose(per_seed[..., 0], per_seed[..., 1:4].sum(axis=-1), atol=1e-9)
    detail = []
    for j, contrast in enumerate(("A", "B", "excess")):
        for k, field in enumerate(FIELDS):
            z = per_seed[:, j, k]
            b = weighted[:, j, k]
            detail.append(dict(contrast=contrast, field=field, difference=z.mean(),
                               p025=np.quantile(b, .025), p975=np.quantile(b, .975),
                               positive_seeds=(z>1e-10).sum(), negative_seeds=(z<-1e-10).sum()))
    save(pd.DataFrame(detail), "diagnostics/vote_changes.csv")
    ratios = []
    for j, contrast in enumerate(("A", "excess")):
        ix = 2*j
        total = weighted[:, ix, 0]
        ok = np.abs(total) > 1e-10
        share = weighted[ok, ix, 1]/total[ok]
        estimate = per_seed[:, ix, 1].mean()/per_seed[:, ix, 0].mean()
        ratios.append(dict(contrast=contrast, center_over_true_change=estimate, draws=len(share),
                           p025=np.quantile(share, .025), p975=np.quantile(share, .975),
                           nonpositive_total=int((total <= 0).sum())))
    save(pd.DataFrame(ratios), "diagnostics/vote_shares.csv")
    rows = []
    for group in ("person", "platform", "label"):
        for key, ix in dev.groupby(group).indices.items():
            for j, contrast in enumerate(("A", "B", "excess")):
                rows.append(dict(group=group, value=key, records=len(ix), contrast=contrast,
                                 **dict(zip(FIELDS, values[ix, j].mean(axis=0)))))
    save(pd.DataFrame(rows), "diagnostics/vote_groups.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    args = ap.parse_args()
    data = meta("dev")
    with threadpool_limits(limits=1):
        result = recover(args.cache, data)
        summarize(result, data)
