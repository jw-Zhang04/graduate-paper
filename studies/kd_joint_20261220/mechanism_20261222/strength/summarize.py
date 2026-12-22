"""Summarize every locked pair, retaining the deterministic ties outside support."""
from support import HERE, PANEL, references, pd, np

KEY = ["panel", "h", "seed"]
TOL = 1e-10


def summarize(x):
    batch_ok = x.trained & (x.batch_entropy <= TOL) & (x.batch_kl >= -TOL) & (x.batch_norm2 <= TOL)
    return dict(n=len(x), folds=x.h.nunique(), seeds=x.seed.nunique(), moved=x.moved.mean(),
                distance=x.distance.mean(), V_B=x.V_B.mean(), R_B=x.R_B.mean(),
                gap=x.net_B.mean(), median=x.net_B.median(), above=(x.net_B>TOL).sum(),
                below=(x.net_B< -TOL).sum(), V_free=x.V_free_B.mean(), R_free=x.R_free_B.mean(),
                free_gap=x.free_B.mean(), free_above=(x.free_B>TOL).sum(),
                ratio_gap=x.ratio_gap.mean(), ratio_above=(x.ratio_gap>TOL).sum(),
                total_above=(x.net_response>TOL).sum(), gain_above=(x.net_gain>TOL).sum(),
                original_gap=x.original_gap.mean(), batch_gap=x.batch_B.mean(),
                batch_above=(x.batch_B>TOL).sum(), batch_constrained=batch_ok.sum(),
                batch_constrained_above=(batch_ok & (x.batch_B>TOL)).sum())


def main():
    old = []
    for panel in PANEL:
        _, ref, _ = references(panel)
        v = ref.xs("V",level="arm")
        r = ref[ref.index.get_level_values("arm").str.startswith("R")].net_B.groupby(level=["h","seed"]).mean()
        old.append(pd.DataFrame(dict(panel=panel, V_B=v.net_B, V_free_B=v.free_B,
                                     original_gap=v.net_B-r)).reset_index())
    design = pd.read_csv(HERE/"support_l2.csv")[KEY + ["moved","distance"]].set_index(KEY)
    fit = pd.read_csv(HERE/"training.csv").set_index(KEY)
    assert set(fit.index) == set(design[design.moved>0].index)
    all_cells = design.join(pd.concat(old).set_index(KEY),validate="1:1")
    np.testing.assert_allclose(all_cells.loc[fit.index,fit.columns.intersection(all_cells.columns)],
                               fit[fit.columns.intersection(all_cells.columns)], atol=1e-10,rtol=0)
    full = all_cells.join(fit[["R_B","R_free_B","net_B","free_B","batch_B","net_response","net_gain",
                               "batch_entropy","batch_kl","batch_norm2"]], validate="1:1")
    identical = full.moved == 0
    full.loc[identical,["R_B","R_free_B"]] = full.loc[identical,["V_B","V_free_B"]].to_numpy()
    full.loc[identical,["net_B","free_B","batch_B","net_response","net_gain",
                         "batch_entropy","batch_kl","batch_norm2"]] = 0.
    assert full.notna().all().all() and (full[["R_free_B","V_free_B"]] > 0).all().all()
    full["ratio_gap"] = full.V_B/full.V_free_B - full.R_B/full.R_free_B
    full["main"] = (full.moved >= 4) & (full.distance >= .25)
    full["trained"] = ~identical
    assert len(full) == 120 and full.main.sum() == 72 and full.trained.sum() == 91
    full = full.reset_index()
    full.to_csv(HERE/"cells.csv",index=False)
    stats = []
    for name, group in [("main",full[full.main]), ("nonidentity",full[full.trained]), ("all",full)]:
        for panel, x in [("pooled",group), *group.groupby("panel")]:
            stats.append(dict(scope=name, panel=panel, **summarize(x)))
    df = pd.DataFrame(stats)
    df.to_csv(HERE/"summary.csv",index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
