"""Post-hoc check of walking errors across complete recordings or one recording split in time."""
from transfer import model
from common import RESULT, DS, FOLDS, SEEDS, ce, np, pd, torch, inputs, classes
from learning import logits, WIS
from scipy.stats import rankdata


def split(ds, t):
    if ds == "KU":
        # Keep whole files together, even if 1002 has one excluded recording.
        records = t.file.str.extract(r"_(\d+)\.csv$", expand=False).astype(int)
        _, id = np.unique(records, return_inverse=True)
        assert records.nunique() == t.file.nunique() >= 2
        return id % 2
    if ds == "MOT":
        assert set(t.trial) == {7, 8}
        return t.trial.to_numpy() - 7
    assert t.window.is_monotonic_increasing
    return (np.arange(len(t)) >= len(t) // 2).astype(int)


def main():
    torch.set_num_threads(2)
    rows = []
    for ds in DS:
        d, _, _, t, a, _ = inputs(ds)
        x = torch.from_numpy(ce.worker_args(t.assign(**{"eval": False}), a, {})[0])
        for h in FOLDS:
            train = set(d.person[d.fold != h])
            mark = t.fold.to_numpy() == h
            fold = t[mark].reset_index(drop=True)
            walk = fold[classes(ds)[fold.y] == 0]
            for s in SEEDS:
                net = model(ds, h, s, train)
                pred = WIS[logits(net, x[mark]).argmax(1)]
                for u, part in walk.groupby("person"):
                    side = split(ds, part)
                    for j in [0, 1]:
                        p = pred[part.index[side == j]]
                        rows.append([ds, h, u, s, j, len(p), sum(p == 0), sum(p == 2)])
    idx = ["ds", "h", "person", "seed"]
    details = pd.DataFrame(rows, columns=idx + ["side", "n", "right", "stairs"])
    assert len(details) == 90 * 6 * 2 and not details.duplicated(idx + ["side"]).any()
    details.to_csv(RESULT / "walking_segments.csv", index=False)
    per = details.groupby(idx).sum()
    check = 100 * per.stairs / per.n
    for ds in DS:
        if ds == "WISDM":
            w = pd.read_csv(RESULT / "people.csv.gz").query("ds=='WISDM' and teacher=='tree' and arm=='CE'")
            np.testing.assert_allclose(
                check.loc[ds], w.set_index(idx).WS.loc[ds].sort_index(), atol=1e-9, rtol=0
            )
        else:
            for h in FOLDS:
                for s in SEEDS:
                    g = pd.read_csv(RESULT / "learning" / ds / f"fold{h}_{s}.csv.gz")
                    z = g.query("arm=='five' and step==600 and split=='held' and action=='walk'")
                    for x in z.itertuples():
                        assert abs(check.loc[(ds, h, x.person, s)] - x.to_stairs) < 1e-10
    people = details.groupby(["ds", "person", "side"]).mean(numeric_only=True)
    paired = (100 * people.stairs / people.n).unstack("side")
    paired.columns = ["A", "B"]
    paired["all"] = check.groupby(["ds", "person"]).mean()
    paired.to_csv(RESULT / "walking_people.csv")
    rows = []
    for ds, g in paired.groupby(level="ds"):
        rng = np.random.default_rng(22122026)
        sample = rng.integers(0, len(g), (25000, len(g)))
        # Bootstrap Spearman correlation, resampling people as pairs.
        x, y = [rankdata(k.to_numpy()[sample], axis=1) for k in (g.A, g.B)]
        x -= x.mean(1, keepdims=True)
        y -= y.mean(1, keepdims=True)
        norm = np.sqrt((x * x).sum(1) * (y * y).sum(1))
        good = norm > 0
        assert good.mean() > 0.99
        lo, hi = np.percentile((x * y).sum(1)[good] / norm[good], [2.5, 97.5])
        rows.append(
            [
                ds,
                len(g),
                g.A.mean(),
                g.B.mean(),
                g.A.corr(g.B, method="spearman"),
                lo,
                hi,
                (g.A > 50).sum(),
                (g.B > 50).sum(),
                ((g.A > 50) & (g.B > 50)).sum(),
                (g["all"] > 50).sum(),
            ]
        )
        print(ds, g.nlargest(3, "all").round(2).to_string())
    out = pd.DataFrame(
        rows, columns="ds n A B rho low high A_over50 B_over50 both_over50 pooled_over50".split()
    )
    out.to_csv(RESULT / "walking_repeat.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
