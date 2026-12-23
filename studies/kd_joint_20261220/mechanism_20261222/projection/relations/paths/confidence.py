"""Post-hoc contrasts of paired heads at identical features, on fixed test windows."""
from analyze_paths import HERE, P, SEEDS, DATASETS, manifest, logsumexp, pd, np


def margins(z, y):
    z = z.astype(float)
    static = y >= z.shape[1] - 2
    group = logsumexp(z[:, -2:], axis=1) - logsumexp(z[:, :-2], axis=1)
    seat = z[static, -2] - z[static, -1]
    return dict(
        between=group * np.where(static, 1, -1), static=seat * np.where(y[static] == z.shape[1] - 2, 1, -1)
    )


def cost(gap):
    return np.logaddexp(0, -gap)


def panel(ds):
    df = manifest(ds)
    with np.load(P / f"{ds}.npz") as base, np.load(HERE / f"{ds}.npz") as new:
        for h, sub in df.groupby("fold"):
            y = sub.y.to_numpy()
            users = sub.person.to_numpy()
            weights = 1 / sub.groupby("person").y.transform("size").to_numpy()
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                pp = margins(base[stem + "P2"], y)
                for j in (1, 2, 3):
                    x = f"X{j}"
                    for tr in ("P", x):
                        high = pp if tr == "P" else margins(new[stem + x + "_P"], y)
                        low = margins(new[stem + tr + "_" + x], y)
                        for tag, v in high.items():
                            w = low[tag]
                            mask = y >= sub.y.nunique() - 2 if tag == "static" else np.ones(len(y), bool)
                            # A descriptive rescaling within one held fold. The truth sign cancels.
                            scale = (weights[mask] * v) @ w / ((weights[mask] * w) @ w)
                            assert scale > 0 and not (v == 0).any() and not (w == 0).any()
                            for u, ix in sub.groupby("person").indices.items():
                                a, b = v[users[mask] == u], w[users[mask] == u]
                                n = len(ix)
                                good = (a > 0) & (b > 0)
                                bad = (a < 0) & (b < 0)
                                diff = cost(a) - cost(b)
                                yield dict(
                                    panel=ds,
                                    h=h,
                                    person=u,
                                    seed=seed,
                                    draw=j,
                                    trajectory=tr[0],
                                    metric=tag,
                                    total=diff.sum() / n,
                                    correct=diff[good].sum() / n,
                                    wrong=diff[bad].sum() / n,
                                    flip=diff[~(good | bad)].sum() / n,
                                    old_error=100 * (b < 0).mean(),
                                    error=100 * ((a < 0).mean() - (b < 0).mean()),
                                    abs_gap=(abs(a) - abs(b)).mean(),
                                    scale=scale,
                                    rescaling=(cost(scale * b) - cost(b)).sum() / n,
                                    residual=(cost(a) - cost(scale * b)).sum() / n,
                                )


if __name__ == "__main__":
    raw = pd.DataFrame(row for ds in DATASETS for row in panel(ds))
    assert len(raw) == 112 * 6 * 3 * 2 * 2
    np.testing.assert_allclose(raw.total, raw.correct + raw.wrong + raw.flip, atol=1e-12)
    np.testing.assert_allclose(raw.total, raw.rescaling + raw.residual, atol=1e-12)
    users = raw.groupby(["panel", "metric", "person"]).mean(numeric_only=True).loc[:, "total":]
    results = users.groupby(["panel", "metric"]).mean()
    checks = (
        pd.read_csv(HERE / "effects.csv")
        .query("switch=='static' and term=='head'")
        .set_index(["panel", "metric"])
    )
    np.testing.assert_allclose(results.total, checks.loc[results.index, "mean"], atol=1e-12)
    users.to_csv(HERE / "confidence.csv")
    print(results.round(7).to_string())
    print(results.groupby("metric").mean().round(7).to_string())
    print((users > 1e-10).groupby(["panel", "metric"]).sum().to_string())
    print(raw.groupby(["panel", "metric"]).scale.agg(["min", "max"]).round(5))
