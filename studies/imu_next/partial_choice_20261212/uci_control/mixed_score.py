"""Compare fixed-side and mixed-side UCI fits without changing the original tables."""
from collections import defaultdict
import argparse

from panels import HERE, GROUPS
from mixed_fit import side_table
from score import ACTIVITIES, DRAWS, LABELS, f1, metrics, person_counts, read, signs, summarize, weighted
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

CONTRASTS = (("mixed", "uniform"), ("mixed", "routed"), ("routed", "uniform"))


def load_mixed(group, table, labels, side, version):
    pieces = []
    for start in (1, 21):
        idx = slice(start-1, start+19)
        with np.load(HERE / f"mixed_{group}_{start:02d}.npz") as data:
            for name, expected in (("seeds", np.arange(start, start+20)), ("first_row", table.first_row),
                                   ("labels", labels[:, idx]), ("side", side[idx])):
                np.testing.assert_array_equal(data[name], expected)
            assert str(data["sklearn"]) == version
            pieces.append(data["pred"])
    p = np.concatenate(pieces, axis=-3)
    assert p.shape == (2, 2, 2, 2, 2, 2, 40, 2, len(table)) and 0 <= p.min() <= p.max() < 6
    return p


def route(uniform, side):
    # A panel selects one of the two old forests. Its own gyro side and near/far
    # input then agree exactly with those for the mixed model of the same seed.
    left, right = uniform[:, :, :, :, 0], uniform[:, :, :, :, 1]
    return np.stack([np.where((side ^ flip)[:, None, :], right, left) for flip in (0, 1)], axis=4)


def reference_check(group, table, labels, side, results):
    # No model is refitted or selected: hold each original unseen-chain model
    # fixed and only relabel the two central test inputs as near and far.
    a, ya, h, _ = read(group, "half0", table)
    b, yb, other, _ = read(group, "half1", table)
    np.testing.assert_array_equal(ya, labels)
    np.testing.assert_array_equal(yb, labels)
    np.testing.assert_array_equal(h, other)
    unseen = np.where(h, a, b)
    _, ids = np.unique(table.subject, return_inverse=True)
    for li, label in enumerate(LABELS):
        for ti, trees in enumerate((8, 128)):
            p = unseen[li, ti]
            def assign(mask):
                swap = (mask[None, :, None, :] ^ np.arange(2)[:, None, None, None])
                # Training gyro side is axis 2 of (mode, acc, gyro, phase, seed, test, panel).
                return np.where(swap[:, None, :, :, :], p[..., ::-1, :], p)
            x, y = assign(side), assign(1-side)
            np.testing.assert_array_equal(x, y[..., ::-1, :])
            def effect(z):
                sc = f1(person_counts(z, labels[li], ids).sum(axis=0)).mean(axis=-1)
                return (sc[0, ..., 0]-sc[0, ..., 1]) - (sc[1, ..., 0]-sc[1, ..., 1])
            deltas, reverse = effect(x), effect(y)
            np.testing.assert_allclose(deltas, -reverse, atol=1e-10, rtol=0)
            results["reference_symmetry"].append(dict(group=group, labels=label, trees=trees,
                panels=len(table), swapped_entries=x.size, paired_deltas=deltas.size,
                max_abs_sum_pp=np.max(abs(deltas+reverse))))


def estimate(p, y, table, weights):
    users, ids = np.unique(table.subject, return_inverse=True)
    stats = person_counts(p, y, ids)
    scores = f1(stats.sum(axis=0))
    # Independently check the two complementary layouts and both candidate modes.
    for m, a, flip, parity, seed, side in [(0, 0, 0, 1, 0, 0), (1, 1, 1, 0, 39, 1)]:
        direct = f1_score(y[seed], p[m, a, flip, parity, seed, side], labels=np.arange(6),
                          average=None, zero_division=0)
        np.testing.assert_allclose(scores[m, a, flip, parity, seed, side], 100*direct, atol=1e-10, rtol=0)
    by_seed = scores.mean(axis=(1, 2, 3, 6)).transpose(1, 0, 2)
    by_class = scores.mean(axis=(1, 2, 3, 4)).transpose(2, 0, 1)
    omission = weighted(stats, 1 - np.eye(len(users)))
    hit = 100 * (p == y[:, None, :]).mean(axis=(1, 2, 3, 4))
    activity = table.label.to_numpy()
    person = []
    for j in range(len(users)):
        mask = ids == j
        rates = [hit[..., mask & (activity == c)].mean(-1) for c in np.unique(activity[mask])]
        person.append(np.mean(rates, axis=0))
    return by_seed, weighted(stats, weights), np.stack(person), omission, by_class


def report(key, values, table, results):
    by_seed, draws, by_person, omitted, by_class = values
    omit = metrics(omitted)["delta"]
    person_delta = metrics(by_person)["delta"]
    row = summarize(dict(key, people=len(by_person), panels=len(table)), by_seed, draws)
    paired = metrics(draws)
    for metric in ("total_near", "body_near", "total_far", "body_far", "gap_near", "gap_far"):
        row[metric+"_p025"], row[metric+"_p975"] = np.percentile(paired[metric], [2.5, 97.5])
    row.update(**signs(person_delta, "person"), equal_person_recall_delta=person_delta.mean(),
               omit_subject_min=omit.min(), omit_subject_max=omit.max())
    for s, x in enumerate(by_seed, 1):
        results["seeds"].append(dict(key, seed=s, **metrics(x)))
    for j, (user, sub) in enumerate(table.groupby("subject", sort=True)):
        results["people"].append(dict(key, subject=user, panels=len(sub), classes=sub.label.nunique(),
            **metrics(by_person[j]), omit_subject_macro_delta=omit[j]))
    if key["labels"] == "real":
        for c, name in enumerate(ACTIVITIES):
            term = metrics(by_class[c])["delta"]
            results["activities"].append(dict(key, activity=name, class_f1_delta=term,
                contribution=term/6, omit_class_macro_delta=(6*row["delta"]-term)/5))
    results["summary"].append(row)


def process(group, results, preview):
    panels = pd.read_csv(HERE / "panels.csv")
    table = panels[panels.group == group].reset_index(drop=True)
    uniform, labels, _, version = read(group, "all", table)
    side = side_table(group, panels)
    mixed = load_mixed(group, table, labels, side, version)
    routed = route(uniform, side)
    # Complementing the assignment preserves both original per-panel predictions
    # as a multiset at every seed, orientation, mode and endpoint.
    np.testing.assert_array_equal(np.sort(uniform, axis=4), np.sort(routed, axis=4))
    for k, assignment in enumerate(side, 1):
        assert set(assignment) == {0, 1}
        results["support"].append(dict(group=group, seed=k, panels=len(table),
            first_left=int((assignment==0).sum()), first_right=int(assignment.sum()),
            reverse_left=int(assignment.sum()), reverse_right=int((assignment==0).sum())))
    if not preview:
        reference_check(group, table, labels, side, results)
    n = table.subject.nunique()
    rng = np.random.default_rng([20261212, 2, GROUPS.index(group)])
    w = rng.multinomial(n, np.full(n, 1/n), 1 if preview else DRAWS).astype(float)
    for li, label in enumerate(LABELS):
        for ti, trees in enumerate((8, 128)):
            results_by_policy = {}
            for name, predictions in (("uniform", uniform), ("routed", routed), ("mixed", mixed)):
                results_by_policy[name] = estimate(predictions[li, ti], labels[li], table, w)
            for a, b in CONTRASTS:
                results_by_policy[a+"_minus_"+b] = tuple(
                    x-y for x, y in zip(results_by_policy[a], results_by_policy[b]))
            np.testing.assert_allclose(results_by_policy["routed_minus_uniform"][2], 0, atol=1e-10, rtol=0)
            for name, values in results_by_policy.items():
                report(dict(group=group, trees=trees, labels=label, policy=name), values, table, results)


def main(preview):
    results = defaultdict(list)
    for group in ([preview] if preview else GROUPS):
        process(group, results, preview)
    summary = pd.DataFrame(results["summary"])
    print(summary[["group", "trees", "labels", "policy", "total_gain", "body_gain", "delta",
                   "person_negative_n", "seed_negative_n"]].round(3).to_string(index=False))
    if preview:
        return
    keys = ["group", "trees", "labels"]
    old = pd.read_csv(HERE / "summary.csv")
    old = old[old.regime == "all"].set_index(keys).sort_index()
    original = summary[summary.policy == "uniform"].set_index(keys).sort_index()
    for col in old.columns.intersection(original.columns):
        np.testing.assert_allclose(original[col], old[col], atol=1e-8, rtol=0)
    effects = summary.pivot(index=keys, columns="policy", values="delta")
    np.testing.assert_allclose(effects.mixed_minus_uniform,
                               effects.mixed_minus_routed + effects.routed_minus_uniform, atol=1e-10, rtol=0)
    for name, rows in results.items():
        pd.DataFrame(rows).to_csv(HERE / f"mixed_{name}.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", choices=GROUPS, help="Print point estimates for one completed group")
    with threadpool_limits(limits=1):
        main(parser.parse_args().preview)
