"""Reselect on the archived 50-person predictions; never fit or read raw recordings."""
import os
from itertools import combinations, product
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INNER = HERE.parents[1] / "outer_audio_source_20261203"
OUTER = HERE.parents[1] / "outer_record_choice_20261203"
CELLS = ("same_same", "same_other", "other_same", "other_other")
MODES = ("native", "common_g", "rms")  # First in this order wins an exact tie.
PEOPLE, CLASSES, DRAWS = 50, 15, 2000
SEEDS = range(1, 21)


def counts(y, predictions, person):
    """Per model, participant and class: twice TP and the sum of true/predicted counts."""
    person = np.asarray(person, dtype=int)

    def histogram(labels):
        return np.bincount(labels, minlength=PEOPLE * CLASSES).reshape(PEOPLE, CLASSES)

    actual = histogram(person * CLASSES + y)
    rows = []
    for p in predictions.reshape(-1, len(y)):
        hit = p == y
        twice = 2 * histogram(person[hit] * CLASSES + y[hit])
        rows.append(np.stack((twice, actual + histogram(person * CLASSES + p)), axis=1))
    return np.array(rows).reshape(*predictions.shape[:-1], PEOPLE, 2, CLASSES)


def macro(stats, weights):
    # Each row of weights selects whole participants; never pool seed predictions.
    matrix = np.moveaxis(stats, -3, 0).reshape(PEOPLE, -1)
    values = (weights @ matrix).reshape(len(weights), *stats.shape[:-3], 2, CLASSES)
    num, den = values[..., 0, :], values[..., 1, :]
    return 100 * np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0).mean(axis=-1)


def check_scores(stats, keys, source, field):
    expected = source.reindex(pd.MultiIndex.from_product(keys))[field].to_numpy()
    assert len(source) == len(expected)
    np.testing.assert_allclose(stats.ravel(), expected, rtol=0, atol=1e-10)


def all_halves(inner_scores, outer_by_route, contrasts):
    """Each unordered split appears once, with seed 1 in the first half. Score both directions."""
    # Use all C(19, 9) allocations to check dependence on the arbitrary first-ten split.
    rest = np.array(list(combinations(range(1, 20), 9)), dtype=np.int8)
    results = []
    for group in np.array_split(rest, 48):
        first = np.zeros((len(group), 20))
        first[:, 0] = 1
        first[np.arange(len(group))[:, None], group] = 1
        halves = []
        for selection in (first, 1 - first):
            sums = selection @ inner_scores.reshape(-1, 20).T
            choices = sums.reshape(-1, 3, 4, 3).argmax(-1)  # split, fold, policy
            codes = np.ravel_multi_index(tuple(choices.transpose(1, 0, 2)), (3, 3, 3))
            fixed = np.broadcast_to([0, 13, 26], (len(group), 3))  # 000, 111, 222 in base 3
            scores = outer_by_route[np.column_stack((codes, fixed))]
            halves.append([(scores * mask[:, None, :]).sum(-1) / 10 for mask in (1 - selection, selection)])
        results.append(np.mean(halves, axis=0))
    disjoint, shared = np.concatenate(results, axis=1)
    assert len(disjoint) == 92378
    names = (*CELLS, *MODES)
    for row in contrasts:
        a, b = names.index(row["policy"]), names.index(row["comparison"])
        delta = disjoint[:, a] - disjoint[:, b]
        low, median, high = np.percentile(delta, [2.5, 50, 97.5])
        yield dict(policy=names[a], comparison=names[b], splits=len(delta),
                   first_ten_split_pp=delta[0], disjoint_mean_pp=delta.mean(),
                   disjoint_q025_pp=low, disjoint_median_pp=median, disjoint_q975_pp=high,
                   negative_n=(delta < 0).sum(), zero_n=(delta == 0).sum(), positive_n=(delta > 0).sum(),
                   shared_mean_pp=(shared[:, a] - shared[:, b]).mean())


def main():
    inner = pd.read_csv(INNER / "inner_index.csv").sort_values(["fold", "position"])
    outer = pd.read_csv(OUTER / "test_index.csv")
    keys = ["record", "window", "person", "class_id"]
    linked = inner.merge(outer, on=keys, validate="many_to_one")
    assert len(inner) == len(linked) == 3324 and (linked.fold != linked.outer_fold).all()
    assert (inner.groupby(keys).size() == 2).all() and not outer.duplicated(["record", "window"]).any()
    assert outer.record.nunique() == 831 and (outer.groupby("record").outer_fold.nunique() == 1).all()
    np.testing.assert_array_equal(np.bincount(outer.outer_fold), [831] * 3)
    np.testing.assert_array_equal(np.unique(outer.person), np.arange(PEOPLE))
    np.testing.assert_array_equal(inner.position, np.tile(np.arange(1108), 3))
    with np.load(INNER / "inner_predictions.npz") as data:
        for field, expected in (("cells", CELLS), ("modes", MODES), ("seeds", SEEDS)):
            np.testing.assert_array_equal(data[field], expected)
        pi, yi = data["predictions"], data["truth"]
        np.testing.assert_array_equal(yi.ravel(), inner.class_id)
    with np.load(OUTER / "outer_predictions.npz") as data:
        for field, column in (("truth", "class_id"), ("person", "person"), ("record", "record")):
            np.testing.assert_array_equal(data[field], outer[column])
        po, yo = data["predictions"][:3], data["truth"]
    assert pi.shape == (3, 4, 3, 20, 1108) and po.shape == (3, 20, 2493)
    assert all(0 <= x.min() and x.max() < CLASSES for x in (pi, yi, po, yo))

    bootstrap = np.random.default_rng(2718).multinomial(PEOPLE, np.full(PEOPLE, 1 / PEOPLE), DRAWS)
    weights = np.vstack([np.ones(PEOPLE), bootstrap, 1 - np.eye(PEOPLE)])
    draws, loo = slice(1, 1 + DRAWS), slice(1 + DRAWS, None)
    in_stats, out_stats = [], []
    for fold in range(3):
        in_stats.append(counts(yi[fold], pi[fold], inner.loc[inner.fold == fold, "person"]))
        mask = outer.outer_fold.to_numpy() == fold
        out_stats.append(counts(yo[mask], po[..., mask], outer.person[mask]))
    out_stats = np.stack(out_stats)
    original = np.stack([macro(s, weights[:1])[0] for s in in_stats])
    check_scores(original, [range(3), CELLS, MODES, SEEDS],
                 pd.read_csv(INNER / "inner_scores.csv", index_col=[0, 1, 2, 3]), "inner_macro_f1_pct")
    check_scores(macro(out_stats, weights[:1])[0], [range(3), MODES, SEEDS],
                 pd.read_csv(OUTER / "scores.csv", index_col=[0, 1, 2]), "outer_pct")
    old_choices = pd.read_csv(INNER / "choices.csv").set_index(["fold", "cell"])

    # Recompute the three winners for each participant draw in small batches.
    chosen = np.stack([np.concatenate([macro(s, w).mean(-1).argmax(-1)
                                       for w in np.array_split(weights, 16)]) for s in in_stats], axis=-1)
    routes = {cell: chosen[:, c] for c, cell in enumerate(CELLS)}
    routes.update({mode: np.full((len(weights), 3), m) for m, mode in enumerate(MODES)})

    def pooled(route):
        return sum(out_stats[f, m] for f, m in enumerate(route))

    stability, fixed, reselected = [], {}, {}
    old_policy = pd.read_csv(INNER / "outer_policy.csv").set_index("policy")
    for policy, route in routes.items():
        first = route[0]
        names = [MODES[i] for i in first]
        if policy in CELLS:
            assert names == [old_choices.loc[(f, policy), "choice"] for f in range(3)]
            stability.append(dict(policy=policy, fold0=names[0], fold1=names[1], fold2=names[2],
                                  draws=DRAWS, original_route_n=np.all(route[draws] == first, axis=1).sum(),
                                  avoid_native_n=np.all(route[draws] != 0, axis=1).sum(),
                                  leave_one_person_changed_n=np.any(route[loo] != first, axis=1).sum()))
        fixed[policy] = macro(pooled(first), weights).mean(-1)
        np.testing.assert_allclose(fixed[policy][0], old_policy.at[policy, "outer_macro_f1_pct"], rtol=0, atol=1e-10)
        scores = fixed[policy].copy()
        for alternative in np.unique(route, axis=0):
            if np.array_equal(first, alternative):
                continue
            mask = np.all(route == alternative, axis=1)
            scores[mask] = macro(pooled(alternative), weights[mask]).mean(-1)
        reselected[policy] = scores

    contrasts = []
    for ref in pd.read_csv(INNER / "contrasts.csv").itertuples():
        a, b = ref.policy, ref.comparison
        delta = fixed[a] - fixed[b]
        low, high = np.percentile(delta[draws], [2.5, 97.5])
        np.testing.assert_allclose([delta[0], low, high], [ref.delta_pp, ref.low_pp, ref.high_pp],
                                   rtol=0, atol=1e-10)
        diff = reselected[a] - reselected[b]
        same = np.all(routes[a] == routes[b], axis=1)
        assert np.all(diff[same] == 0)
        d = diff[draws]
        q025, median, q975 = np.percentile(d, [2.5, 50, 97.5])
        contrasts.append(dict(policy=a, comparison=b, delta_pp=delta[0], fixed_q025_pp=low, fixed_q975_pp=high,
                              reselect_q025_pp=q025, reselect_median_pp=median, reselect_q975_pp=q975,
                              draws=DRAWS, negative_n=(d < 0).sum(), zero_n=(d == 0).sum(), positive_n=(d > 0).sum(),
                              same_route_n=same[draws].sum(), leave_one_min_pp=diff[loo].min(),
                              leave_one_max_pp=diff[loo].max()))

    halves = []
    for inner_ids, outer_ids in [(slice(0, 10), slice(10, 20)), (slice(10, 20), slice(0, 10))]:
        picks = original[..., inner_ids].mean(-1).argmax(-1).T
        selected = dict(zip(CELLS, picks))
        selected.update({m: routes[m][0] for m in MODES})
        scores = {k: macro(pooled(v), weights[:1])[0, outer_ids].mean() for k, v in selected.items()}
        for k, v in selected.items():
            names = [MODES[i] for i in v]
            halves.append(dict(selection_seeds=f"{inner_ids.start+1}..{inner_ids.stop}",
                               evaluation_seeds=f"{outer_ids.start+1}..{outer_ids.stop}",
                               policy=k, fold0=names[0], fold1=names[1], fold2=names[2],
                               outer_macro_f1_pct=scores[k], vs_common_g_pp=scores[k] - scores["common_g"],
                               vs_same_other_pp=scores[k] - scores["same_other"]))

    route_scores = np.stack([macro(pooled(route), weights[:1])[0] for route in product(range(3), repeat=3)])
    splits = list(all_halves(original, route_scores, contrasts))
    split_means = pd.DataFrame(halves).groupby("policy").outer_macro_f1_pct.mean()
    for result in splits:
        difference = split_means[result["policy"]] - split_means[result["comparison"]]
        np.testing.assert_allclose(result["first_ten_split_pp"], difference, rtol=0, atol=1e-10)
    for name, rows in (("bootstrap_choices", stability), ("bootstrap_contrasts", contrasts),
                       ("split_half", halves), ("all_splits", splits)):
        pd.DataFrame(rows).to_csv(HERE / f"{name}.csv", index=False, float_format="%.10f")
    print(f"Verified {original.size} inner scores, 180 outer scores, 12 choices, 7 pooled scores, "
          f"{len(contrasts)} fixed contrasts and bounds. Replayed {DRAWS} draws, {PEOPLE} omissions "
          f"and {splits[0]['splits']} seed splits.")


if __name__ == "__main__":
    main()
