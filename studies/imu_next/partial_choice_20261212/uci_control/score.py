"""Recompute UCI HAR contrasts from saved panel predictions, without refitting."""
from collections import defaultdict
import argparse

from panels import HERE, GROUPS, REFERENCE  # sets thread limits before NumPy
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ACTIVITIES = ("walking", "upstairs", "downstairs", "sitting", "standing", "lying")
ENDPOINTS = ("all", "seen", "unseen")
LABELS = ("real", "permuted")
DRAWS = 2000


def read(group, part, table):
    with np.load(HERE / f"{group}_{part}.npz") as archive:
        p, y, half = archive["pred"], archive["labels"], archive["half"]
        np.testing.assert_array_equal(archive["subject"], table.subject)
        np.testing.assert_array_equal(archive["first_row"], table.first_row)
        np.testing.assert_array_equal(archive["seeds"], np.arange(1, 41))
        expected = np.ones(len(table), bool) if part == "all" else half == int(part[-1])
        np.testing.assert_array_equal(archive["train"], expected)
        version = str(archive["sklearn"])
    assert p.shape == (2, 2, 2, 2, 2, 2, 40, 2, len(table)) and 0 <= p.min() <= p.max() < 6
    assert (y[0] == table.label.to_numpy()).all() and y.shape == (2, 40, len(table))
    assert table.assign(half=half).groupby("chain").half.nunique().max() == 1
    for h in (0, 1):
        original = np.sort(table.label.to_numpy()[half == h])
        assert (np.sort(y[1][:, half == h], axis=1) == original).all()
    return p, y, half, version


def panel_predictions(group, table, preview):
    full, labels, half, version = read(group, "all", table)
    predictions = {"all": full}
    if not preview:
        halves = []
        for h in (0, 1):
            p, y, split, v = read(group, f"half{h}", table)
            np.testing.assert_array_equal(y, labels)
            np.testing.assert_array_equal(split, half)
            assert v == version
            halves.append(p)
        # Each panel is scored once per regime. Same training sizes and side conventions.
        predictions["seen"] = np.where(half == 0, halves[0], halves[1])
        predictions["unseen"] = np.where(half == 1, halves[0], halves[1])
    return predictions, labels, half, version


def person_counts(p, y, ids):
    # Shape of p: mode, acc side, gyro side, phase, seed, near/far, panel.
    n, panels = int(ids.max()) + 1, len(ids)
    base = 6 * ids
    def group_hist(values):
        return np.bincount(values, minlength=6*n).reshape(n, 6)

    truth = np.broadcast_to(y[:, None, :], p.shape).reshape(-1, panels)
    rows = []
    for pred, target in zip(p.reshape(-1, panels), truth):
        hit = pred == target
        twice_tp = 2 * group_hist((base + pred)[hit])
        denominator = group_hist(base + pred) + group_hist(base + target)
        rows.append([twice_tp, denominator])
    return np.moveaxis(np.array(rows).reshape(*p.shape[:-1], 2, n, 6), -2, 0)


def f1(stats):
    numerator, denominator = stats[..., 0, :], stats[..., 1, :]
    return np.divide(100 * numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator > 0)


def weighted(scores, weights):
    # A model is scored on all target panels first, before averaging orientations or seeds.
    person_matrix = scores.reshape(len(scores), -1)
    def batch(w):
        stats = (w @ person_matrix).reshape(len(w), *scores.shape[1:])
        return f1(stats).mean(axis=(2, 3, 4, 5, 7))
    return np.concatenate([batch(weights[i:i+40]) for i in range(0, len(weights), 40)])


def metrics(values):
    total, body = values[..., 0, :], values[..., 1, :]
    a, b = total[..., 0] - total[..., 1], body[..., 0] - body[..., 1]
    result = dict(total_near=total[..., 0], total_far=total[..., 1],
                  body_near=body[..., 0], body_far=body[..., 1],
                  gap_near=total[..., 0]-body[..., 0], gap_far=total[..., 1]-body[..., 1],
                  total_gain=a, body_gain=b, delta=a-b)
    return {k: float(v) if np.ndim(v) == 0 else v for k, v in result.items()}


def signs(x, prefix):
    v = np.asarray(x)
    return {prefix+"_negative_n": int((v < -1e-10).sum()),
            prefix+"_zero_n": int((abs(v) <= 1e-10).sum()),
            prefix+"_positive_n": int((v > 1e-10).sum())}


def summarize(base, values, draws):
    row = dict(base, **metrics(values.mean(axis=0)), **signs(metrics(values)["delta"], "seed"))
    for name in ("total_gain", "body_gain", "delta"):
        low, high = np.quantile(metrics(draws)[name], [0.025, 0.975])
        row[name+"_p025"], row[name+"_p975"] = low, high
    return row


def symmetric_f1(pred, truth, counts, pattern):
    """Two exact, symmetric components on fixed far-correctness strata; see protocol.md."""
    # F1 = 2T/D, where D = true count + predicted count. Axis -2 is near/far here.
    tp = counts[..., 0, :] / 2
    dn, df = counts[..., 0, 1, :], counts[..., 1, 1, :]
    product = dn * df
    # If either D is zero, true support is zero for both sides. Both F1 scores vanish.
    assert not np.any((product == 0) & (tp.sum(axis=-2) != 0))
    def divide(values):
        return np.divide(values, product, out=np.zeros_like(product, dtype=float), where=product > 0)
    alpha = divide(dn + df)
    beta = divide(tp.sum(axis=-2))
    old, new = pred[..., 1, :], pred[..., 0, :]
    y = np.broadcast_to(truth, old.shape)
    tp_change = (new == y).astype(np.int8) - (old == y)
    term1 = tp_change * np.take_along_axis(alpha, y, axis=-1)
    term2 = np.take_along_axis(beta, old, axis=-1) - np.take_along_axis(beta, new, axis=-1)
    n_models = pattern.size // pattern.shape[-1]
    def by_status(term):
        weights = (term[0] - term[1]).ravel()
        return 100 * np.bincount(pattern.ravel(), weights=weights, minlength=4) / (6 * n_models)
    return by_status(term1), by_status(term2)


def paired_errors(key, p, y, correct, counts, delta, ids, results):
    near, far = correct[..., 0, :], correct[..., 1, :]
    pattern = 2 * far[0] + far[1]
    tp_terms, denominator_terms = symmetric_f1(p, y, counts, pattern)
    np.testing.assert_allclose((tp_terms + denominator_terms).sum(), delta, atol=1e-10, rtol=0)
    terms = []
    for k, category in enumerate(("both_wrong", "total_only_wrong", "body_only_wrong", "both_right")):
        mask = pattern == k
        n = mask.sum()
        present = mask.any(axis=(0, 1, 2, 3))
        after = near[:, mask].sum(axis=1)
        before = far[:, mask].sum(axis=1)
        term = 100 * ((after[0] - before[0]) - (after[1] - before[1])) / pattern.size
        terms.append(term)
        rates = 100 * after / n if n else [np.nan, np.nan]
        results["paired_errors"].append(dict(key, far_status=category, trials=n, all_trials=pattern.size,
            panels=present.sum(), people=len(np.unique(ids[present])), near_total_hits=after[0],
            near_body_hits=after[1], near_total_pct=rates[0], near_body_pct=rates[1],
            accuracy_contribution=term, f1_tp_component=tp_terms[k],
            f1_denominator_component=denominator_terms[k], f1_contribution=tp_terms[k]+denominator_terms[k]))
    actual = 100 * ((near[0].mean()-far[0].mean()) - (near[1].mean()-far[1].mean()))
    np.testing.assert_allclose(sum(terms), actual, atol=1e-10, rtol=0)
    return actual


def evaluate(key, p, y, table, weights, results):
    users, ids = np.unique(table.subject, return_inverse=True)
    activities = table.label.to_numpy()
    stats = person_counts(p, y, ids)
    scores = f1(stats.sum(axis=0))
    by_seed = scores.mean(axis=(1, 2, 3, 6)).transpose(1, 0, 2)
    by_class = scores.mean(axis=(1, 2, 3, 4)).transpose(2, 0, 1)
    omission = metrics(weighted(stats, 1 - np.eye(len(users))))["delta"]
    draws = weighted(stats, weights)
    summary = summarize(dict(key, people=len(users), panels=len(table)), by_seed, draws)
    oriented = []
    for flip, name in enumerate(("same_side", "opposite_side")):
        pieces, common = [], []
        for gi, g in enumerate((1, 5)):
            ai = gi ^ flip
            a = (1, 5)[ai]
            pieces.append(scores[:, ai, gi])
            for phase in (0, 1):
                acc = np.arange(64*a, 64*a+128)
                order = (2, 4) if g == 1 else (4, 2)
                common.append([np.intersect1d(acc, 64*t + np.arange(phase ^ 1, 128, 2)).size
                               for t in order])
        assert len(set(map(tuple, common))) == 1 and sum(common[0]) == 32
        per_seed = np.mean(pieces, axis=0).mean(axis=(1, 4)).transpose(1, 0, 2)
        oriented.append(per_seed)
        results["alignment"].append(dict(key, training=name, near_cross_times=common[0][0],
                                         far_cross_times=common[0][1], **metrics(per_seed.mean(axis=0)),
                                         **signs(metrics(per_seed)["delta"], "seed")))
    np.testing.assert_allclose(np.mean(oriented, axis=0), by_seed, atol=1e-10, rtol=0)
    positions = []
    for gi, near in enumerate((2, 4)):
        side = scores[:, :, gi].mean(axis=(1, 2, 5)).transpose(1, 0, 2)
        positions.append(side)
        results["positions"].append(dict(key, training_gyro=(1, 5)[gi], near=near, far=6-near,
                                         **metrics(side.mean(axis=0)), **signs(metrics(side)["delta"], "seed")))
    np.testing.assert_allclose(np.mean(positions, axis=0), by_seed, atol=1e-10, rtol=0)
    for seed, vector in enumerate(by_seed, 1):
        results["seeds"].append(dict(key, seed=seed, **metrics(vector)))

    # Group by physical activity even when success means matching a synthetic label.
    correct = p == y[:, None, :]
    summary["accuracy_delta"] = paired_errors(key, p, y, correct, stats.sum(axis=0), summary["delta"], ids, results)
    hit = 100 * correct.mean(axis=(1, 2, 3, 4))
    people_effects = []
    for j, user in enumerate(users):
        belongs = ids == j
        present = np.unique(activities[belongs])
        rate = np.mean([hit[..., belongs & (activities == c)].mean(-1) for c in present], axis=0)
        people_effects.append(metrics(rate)["delta"])
        results["people"].append(dict(key, subject=user, panels=int(belongs.sum()), classes=len(present),
                                      **metrics(rate), omit_subject_macro_delta=omission[j]))
    summary.update(**signs(people_effects, "person"), omit_subject_min=omission.min(),
                   omit_subject_max=omission.max(), equal_person_recall_delta=np.mean(people_effects))
    for c, name in enumerate(ACTIVITIES):
        mask = activities == c
        row = dict(key, activity=name, panels=int(mask.sum()), people=len(np.unique(ids[mask])),
                   **metrics(hit[..., mask].mean(-1)))
        if key["labels"] == "real":
            term = metrics(by_class[c])["delta"]
            row.update(class_f1_delta=term, contribution=term/6,
                       omit_class_macro_delta=(6 * summary["delta"] - term) / 5)
        results["activities"].append(row)
    results["summary"].append(summary)
    return by_seed, draws


def verify(group, table, full, targets, half, version, estimates, results):
    old = pd.read_csv(REFERENCE / "uci_local.csv")
    old = old[(old.experiment == "opposite_phase") & (old.group == group)].set_index("trees")
    with np.load(REFERENCE / "pro" / "results" / f"phase_{group}.npz") as archive:
        np.testing.assert_array_equal(archive["truth"], table.label)
        np.testing.assert_array_equal(archive["subject"], table.subject)
        pro = archive["pred"][..., 1, :2, :]
    for index, trees in enumerate((8, 128)):
        by_seed = estimates["all", "real", trees][0]
        effect = metrics(by_seed[:20].mean(0))["delta"]
        first = full[0, index, :, :, :, :, :20]
        assert first.shape == pro[index].shape
        error = effect - old.at[trees, "local_delta_pp"]
        # Forest implementation differences are recorded; compare like-for-like local versions.
        if version == old.at[trees, "sklearn"]:
            assert abs(error) < 1e-7, (group, trees, effect, old.at[trees, "local_delta_pp"])
        results["verification"].append(dict(group=group, trees=trees, sklearn=version,
            half0=int((half == 0).sum()), half1=int((half == 1).sum()),
            labels_preserved_pct=100*(targets[0] == targets[1]).mean(),
            first20_delta=effect, last20_delta=metrics(by_seed[20:].mean(0))["delta"],
            prior_local_delta=old.at[trees, "local_delta_pp"], difference=error,
            pro_comparisons=first.size, differing_from_pro=int((first != pro[index]).sum())))


def heldout_chance(group, trees, pred, y, half, results):
    """Expected accuracy for the unseen half under its independent label permutation."""
    observed = 100 * (pred == y[:, None, :]).mean(axis=(1, 2, 3, 6))
    expected = np.zeros_like(observed)
    for h in (0, 1):
        mask = half == h
        frequencies = np.bincount(y[0, mask], minlength=6) / mask.sum()
        expected += 100 * frequencies[pred[..., mask]].mean(axis=(1, 2, 3, 6)) * mask.mean()
    for m, mode in enumerate(("total", "body")):
        for i, side in enumerate(("near", "far")):
            diff = observed[m, :, i] - expected[m, :, i]
            results["heldout_chance"].append(dict(group=group, trees=trees, mode=mode, side=side,
                observed_accuracy=observed[m, :, i].mean(), expected_accuracy=expected[m, :, i].mean(),
                excess_pp=diff.mean(), **signs(diff, "seed")))


def score_group(group, results, preview=False):
    all_panels = pd.read_csv(HERE / "panels.csv")
    table = all_panels[all_panels.group == group].reset_index(drop=True)
    predictions, targets, half, version = panel_predictions(group, table, preview)
    n = table.subject.nunique()
    rng = np.random.default_rng([20261212, 2, GROUPS.index(group)])
    weights = rng.multinomial(n, np.full(n, 1/n), DRAWS if not preview else 1).astype(float)
    estimates = {}
    for regime, pred in predictions.items():
        for j, labels in enumerate(LABELS):
            for i, trees in enumerate((8, 128)):
                key = dict(group=group, trees=trees, regime=regime, labels=labels)
                estimates[regime, labels, trees] = evaluate(key, pred[j, i], targets[j], table, weights, results)
    verify(group, table, predictions["all"], targets, half, version, estimates, results)
    if preview:
        return
    for i, trees in enumerate((8, 128)):
        heldout_chance(group, trees, predictions["unseen"][1, i], targets[1], half, results)
        pairs = [((r, "real"), (r, "permuted")) for r in ENDPOINTS]
        pairs += [(("seen", lab), ("unseen", lab)) for lab in LABELS]
        for first, second in pairs:
            a, b = estimates[(*first, trees)], estimates[(*second, trees)]
            key = dict(group=group, trees=trees, first="_".join(first), second="_".join(second))
            results["contrasts"].append(summarize(key, a[0]-b[0], a[1]-b[1]))


def main(preview=None):
    results = defaultdict(list)
    for group in ([preview] if preview else GROUPS):
        score_group(group, results, bool(preview))
    head = pd.DataFrame(results["summary"])
    print(head[["group", "trees", "regime", "labels", "total_gain", "body_gain", "delta",
                "person_negative_n", "seed_negative_n"]].round(4).to_string(index=False))
    if not preview:
        for name, rows in results.items():
            pd.DataFrame(rows).to_csv(HERE / f"{name}.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", choices=GROUPS, help="Print full-panel point estimates only")
    with threadpool_limits(limits=1):
        main(parser.parse_args().preview)
