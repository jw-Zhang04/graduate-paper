"""Compare the five-class output and hidden scores on the same walk/stair windows as A and X."""
from transfer import model
from common import RESULT, DS, FOLDS, SEEDS, ce, np, pd, torch, inputs, classes
from readout import align, ridge, evaluate, representation, READ, INDEX, describe


def probe(ds):
    d, acc, _, t, ev, _ = inputs(ds)
    y, ty = classes(ds)[d.y], classes(ds)[t.y]
    valid = align(t, ev)[1] if ds == "WISDM" else np.ones(len(t), bool)
    train = torch.from_numpy(ce.worker_args(d.assign(**{"eval": False}), acc, {})[0])
    test = torch.from_numpy(ce.worker_args(t.assign(**{"eval": False}), ev, {})[0])
    rows = []
    for h in FOLDS:
        fit = (d.fold.to_numpy() != h) & np.isin(y, [0, 2])
        score = t.fold.to_numpy() == h
        people = set(d.person[fit])
        assert people.isdisjoint(t.person[score])
        w = ce.weights(d.person.to_numpy()[fit], y[fit], 5)
        tx, vx = train[fit], test[score]
        j = valid[score]
        for s in SEEDS:
            ht, hv, z = representation(model(ds, h, s, people), tx, vx)
            pred = ridge(ht, np.where(y[fit] == 2, 1.0, -1.0), w, hv[j])
            margin = z[:, 2] - z[:, 0]
            for name, values, mask in [
                ("all", margin, score),
                ("output", margin[j], score & valid),
                ("hidden", pred, score & valid),
            ]:
                evaluate(values, ty[mask], t.person.to_numpy()[mask], "WS", (ds, h, s, name), rows)
    a = pd.DataFrame(rows, columns="ds h seed arm person task AUC BER forward reverse".split())
    base = pd.read_csv(RESULT / "pair_order.csv.gz").query("source==@ds").set_index(INDEX).sort_index()
    np.testing.assert_allclose(
        a[a.arm == "all"].set_index(INDEX).sort_index().AUC, base.WS_same, atol=1e-9, rtol=0
    )
    archived = pd.read_csv(READ / f"{ds}_pairs.csv.gz").query("task=='WS'")
    if ds == "WISDM":
        cols = ["AUC", "BER"]
        np.testing.assert_allclose(
            a[a.arm == "hidden"].set_index(INDEX).sort_index()[cols],
            archived[archived.arm == "H"].set_index(INDEX).sort_index()[cols],
            atol=1e-8,
            rtol=0,
        )
    return pd.concat([a, archived[archived.arm.isin(["A", "X"])]], ignore_index=True)


def main():
    torch.set_num_threads(2)
    data = pd.concat([probe(ds) for ds in DS], ignore_index=True)
    assert len(data) == 90 * (3 * 6 + 2) and not data.duplicated(["ds", "arm", *INDEX]).any()
    data.to_csv(RESULT / "walk_readout.csv.gz", index=False)
    keys = ["ds", "person"]
    summary = data.groupby(keys + ["arm"])[["AUC", "BER"]].mean().unstack("arm")
    summary.columns = ["_".join(k) for k in summary.columns]
    f = pd.read_csv(RESULT / "subject_curves.csv.gz").query(
        "arm=='five' and split=='held' and action=='walk'"
    )
    trace = f.pivot(index=keys, columns="point", values="recall")
    np.testing.assert_allclose(trace["original"], trace["600"])
    summary = summary.join(trace.drop(columns="original")).join(
        f[f.point == "600"].set_index(keys)[["to_stairs", "to_run"]]
    )
    assert summary.shape[0] == 90 and not summary.isna().any().any()
    summary.to_csv(RESULT / "walk_people.csv")
    print(summary[summary["600"] < 50].round(2).to_string())
    print(summary.groupby("ds").mean().round(2).to_string())
    stats = []
    for ds, g in data.groupby("ds"):
        for a, b in [("hidden", "output"), ("A", "hidden"), ("X", "A")]:
            u, v = [g[g.arm == k].set_index(INDEX).sort_index() for k in (a, b)]
            if a == "A":
                u = u.droplevel("seed").reindex(v.index.droplevel("seed"))
                u.index = v.index
            assert u.index.equals(v.index)
            for metric in ("AUC", "BER"):
                stats.append(describe(u[metric] - v[metric], ds=ds, metric=metric, pair=a + "-" + b))
    pd.DataFrame(stats).to_csv(RESULT / "walk_diff.csv", index=False)


if __name__ == "__main__":
    main()
