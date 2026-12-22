"""Retrospective labeled-source-trial threshold test, never used to choose a model."""
from transfer import model
from common import RESULT, FOLDS, SEEDS, ce, np, pd, torch, inputs, classes
from learning import logits, WIS
from decisions import describe, rank_probability, INDEX


def collect():
    torch.set_num_threads(2)
    d, _, _, t, a, _ = inputs("MOT")
    x = torch.from_numpy(ce.worker_args(t.assign(**{"eval": False}), a, {})[0])
    rows, directions = [], []
    for h in FOLDS:
        idx = t.fold.to_numpy() == h
        tab = t[idx].reset_index(drop=True)
        subjects = tab.person.unique()
        assert len(subjects) == 6
        label = tab.y.to_numpy()
        y = classes("MOT")[label]
        people = tab.person.to_numpy()
        for s in SEEDS:
            net = model("MOT", h, s, set(d.person[d.fold != h]))
            z = logits(net, x[idx])[:, WIS]
            margin = z[:, 2] - z[:, 0]
            old = z.argmax(1)
            eligible = np.isin(old, [0, 2])
            assert np.all(margin[eligible] != 0)
            for name, src, tgt in [("AB", [7, 1, 3], [8, 2, 4]), ("BA", [8, 2, 4], [7, 1, 3])]:
                origin = tab.trial.isin(src).to_numpy()
                goal = tab.trial.isin(tgt).to_numpy()
                assert not (origin & goal).any()
                assert np.array_equal(origin | goal, np.isin(y, [0, 2]))
                offset = {}
                for u in subjects:
                    m = (people == u) & origin
                    offset[u] = np.mean([np.median(margin[m & (y == c)]) for c in [0, 2]])
                for u in subjects:
                    m = people == u
                    w = goal & m & (y == 0)
                    stairs = goal & m & (y == 2)
                    auc = rank_probability(margin, stairs, w)
                    down, up = stairs & (label == 0), stairs & (label == 1)
                    assert down.any() and up.any() and np.array_equal(stairs, down | up)
                    by_direction = [rank_probability(margin, mask, w) for mask in (down, up)]
                    assert np.isclose(auc, np.average(by_direction, weights=[down.sum(), up.sum()]))
                    directions.append((name, h, u, s, auc, *by_direction))
                    others = np.median([offset[v] for v in subjects if v != u])
                    for arm, b in [("fixed", 0.0), ("peer", others), ("person", offset[u])]:
                        pred = old.copy()
                        ix = eligible & m
                        pred[ix] = np.where(margin[ix] > b, 2, 0)
                        if arm == "fixed":
                            np.testing.assert_array_equal(pred, old)
                        correct = pred == y
                        benefit = (old != y) & correct & m & goal
                        cost = (old == y) & ~correct & m & goal
                        wr, sr = 100 * correct[w].mean(), 100 * correct[stairs].mean()
                        source = 100 * (old[origin & m & (y == 0)] == 2).mean()
                        rows.append(
                            (
                                name,
                                h,
                                u,
                                s,
                                arm,
                                b,
                                auc,
                                source,
                                wr,
                                sr,
                                (wr + sr) / 2,
                                100 * (pred[w] == 2).mean(),
                                100 * (pred[stairs] == 0).mean(),
                                benefit.sum(),
                                cost.sum(),
                            )
                        )
    split = pd.DataFrame(directions, columns="trial h person seed pooled down up".split())
    assert len(split) == 2 * 24 * 6 and not split.duplicated(["trial", *INDEX]).any()
    split.to_csv(RESULT / "boundary_direction.csv", index=False)
    return pd.DataFrame(
        rows,
        columns="trial h person seed arm threshold AUC prior_WS walk stairs balanced WS SW fixed_errors new_errors".split(),
    )


def main():
    raw = collect()
    assert len(raw) == 2 * 24 * 6 * 3 and not raw.duplicated(["trial", "arm", *INDEX]).any()
    rates = pd.read_csv(RESULT / "walking_people.csv").query("ds=='MOT'").set_index("person")
    mean = raw.groupby(["trial", "arm", "person"]).mean().reset_index()
    mean.to_csv(RESULT / "boundary_people.csv", index=False)
    raw.to_csv(RESULT / "boundary_runs.csv.gz", index=False)
    rows, stats = [], []
    for trial, t in raw.groupby("trial"):
        a, b = trial
        fixed = mean[(mean.trial == trial) & (mean.arm == "fixed")].set_index("person").sort_index()
        np.testing.assert_allclose(
            fixed[["prior_WS", "WS"]], rates.loc[fixed.index, [a, b]], atol=1e-9, rtol=0
        )
        severe = set(fixed.index[fixed.prior_WS > 50])
        for group, ids in [
            ("all", set(fixed.index)),
            ("severe", severe),
            ("other", set(fixed.index) - severe),
        ]:
            part = t[t.person.isin(ids)]
            ref = part[part.arm == "fixed"].set_index(INDEX).sort_index()
            for arm, g in part.groupby("arm"):
                fields = ["AUC", "walk", "stairs", "balanced", "WS", "SW"]
                rows.append(
                    dict(
                        trial=trial,
                        group=group,
                        arm=arm,
                        n=len(ids),
                        **g[fields].mean().to_dict(),
                        fix=g.fixed_errors.sum(),
                        harm=g.new_errors.sum(),
                    )
                )
            for arm, control in [("person", "fixed"), ("peer", "fixed"), ("person", "peer")]:
                diff = part[part.arm == arm].set_index(INDEX).sort_index()
                comparator = (
                    ref if control == "fixed" else part[part.arm == control].set_index(INDEX).sort_index()
                )
                for col in ("walk", "stairs", "balanced"):
                    stats.append(
                        describe(
                            diff[col] - comparator[col],
                            trial=trial,
                            group=group,
                            metric=col,
                            pair=arm + "-" + control,
                        )
                    )
    results = pd.DataFrame(rows)
    print(results.round(2).to_string(index=False))
    results.to_csv(RESULT / "boundary.csv", index=False)
    pd.DataFrame(stats).to_csv(RESULT / "boundary_diff.csv", index=False)


if __name__ == "__main__":
    main()
