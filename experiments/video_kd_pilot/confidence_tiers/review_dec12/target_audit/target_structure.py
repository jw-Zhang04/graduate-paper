"""Describe paired teacher target contrasts before any training.

Run from a repository checkout, e.g.
python target_structure.py --repo . --out /tmp/target_structure
Uses only archived development target tables. The two views receive equal
weight. A training clip enters three distinct outer training folds. These
are repeated assignments, not independent clips. No new model is fitted.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import expit


def assignments(repo):
    pilot = repo / "experiments/video_kd_pilot"
    root = pilot / "confidence_tiers"
    manifest = pd.read_csv(pilot / "grouped_v2/manifest.csv")
    dev = manifest[manifest.dataset.eq("rlvs_full") & manifest.fold.ge(0)]
    assert len(dev) == 924 and dev.group.nunique() == 80
    for f in range(4):
        devfit = dev[dev.fold.ne(f)].set_index("clip")
        table = pd.read_csv(root / "mappings" / f"fold{f}.csv").set_index("clip")
        assert table.index.equals(devfit.index)
        np.testing.assert_array_equal(table[["label","group","clip_fold"]], devfit[["label","group","fold"]])
        rank = pd.read_csv(root / "student_order/mappings" / f"fold{f}.csv").set_index("clip").loc[table.index]
        full = pd.read_csv(pilot / "grouped_v2/rlvs_full" / str(f) / "donors.csv").set_index("clip").loc[table.index]
        mean = pd.read_csv(root / "mean_target" / f"targets_fold{f}.csv").set_index("clip").loc[table.index]
        for comp in [rank, mean]:
            np.testing.assert_array_equal(comp[["label","group","clip_fold","tier"]], table[["label","group","clip_fold","tier"]])
        q = expit(table[["raw","flip"]].to_numpy() / 2)
        t = np.where(table.label.to_numpy()[:, None] == 1, q, 1-q)
        np.testing.assert_allclose(t.mean(axis=1), table.true_p_T2, atol=1e-13, rtol=0)
        assert t.min() > .5
        m = mean[["raw_p_T2","flip_p_T2"]].to_numpy()
        for _, ids in table.groupby(["label","tier"]).indices.items():
            # Mean of the other n-1 clips makes a tiny signed contrast with
            # the inclusive average, separately for raw and flip views.
            n = len(ids)
            v = q[ids]
            np.testing.assert_allclose(m[ids], (v.sum(0)-v)/(n-1), rtol=0, atol=1e-13)
        assigns = [("mean", 0, m)]
        for family, donor_table, cols in [("rank", rank, ["donor_clip"]),
                                          ("tier", table, ["11231","11232","11233"]),
                                          ("shuffle", full, ["11231","11232","11233"])]:
            for key in cols:
                index = table.index.get_indexer(donor_table[key])
                assert np.array_equal(np.sort(index), np.arange(len(index)))
                assert np.all(index != np.arange(len(index)))
                np.testing.assert_array_equal(table.label.iloc[index], table.label)
                if family != "shuffle":
                    np.testing.assert_array_equal(table.tier.iloc[index], table.tier)
                if family == "rank":
                    np.testing.assert_allclose(t[index].mean(axis=1), rank.assigned_true_p_T2)
                assigns.append((family, int(key) if key.isdecimal() else 0, q[index]))
        for method, donor_map, other in assigns:
            yield f, method, donor_map, table, t, q - other


def components(fold, method, donor_map, table, t, d):
    data = table[["label","group","tier"]].copy().assign(
        fold=fold, reference=method, donor_map=donor_map,
        common=d.mean(axis=1), view=(d[:, 0]-d[:, 1])/2,
        abs_d=np.abs(d).mean(axis=1), square_d=(d*d).mean(axis=1),
        exact_true_p=t.mean(axis=1), own_view_half_difference=(t[:,0]-t[:,1])/2)
    cell = data.groupby(["label","tier"])
    bygroup = data.groupby(["label","tier","group"])
    center = cell.common.transform("mean")
    group_mean = bygroup.common.transform("mean")
    data["cell_sq"] = center**2
    data["group_sq"] = (group_mean - center)**2
    data["clip_sq"] = (data.common - group_mean)**2
    data["view_sq"] = data.view**2
    # Random regrouping benchmark for center-to-group projection. For n
    # exchangeable observations split across k nonempty groups of fixed
    # sizes, the expected between-group SS is (k-1)/(n-1) of centered SS.
    n = cell.common.transform("size")
    k = cell.group.transform("nunique")
    data["expected_group_sq_exchangeable"] = (data.common - center)**2 * (k-1)/(n-1)
    data["loo_mean_vs_inclusive_abs"] = data.abs_d / n if method=="mean" else np.nan
    for _, g in data.groupby(["label","tier"]):
        total = g.square_d.sum()
        np.testing.assert_allclose(total, g[["cell_sq","group_sq","clip_sq","view_sq"]].to_numpy().sum(), rtol=1e-11, atol=1e-13)
    return data.reset_index()


def summarize(data, grouping):
    records=[]
    for key, g in data.groupby(grouping, sort=False):
        meta = dict(zip(grouping, key))
        ss = g.square_d.sum()
        v = {name + "_share": g[name].sum()/ss for name in ["cell_sq","group_sq","clip_sq","view_sq","expected_group_sq_exchangeable"]}
        records.append(dict(**meta, assignments=len(g), unique_clips=g["clip"].nunique(),
                            mean_abs_target_delta=g.abs_d.mean(), rms_target_delta=np.sqrt(g.square_d.mean()),
                            mean_assigned_true_p_exact=g.exact_true_p.mean(),
                            abs_delta_sum=g.abs_d.sum(), square_delta_sum=ss,
                            full_cell_mean_vs_loo_mean_abs=g.loo_mean_vs_inclusive_abs.mean(), **v))
    return pd.DataFrame(records)


def sampled_views(primary, repo):
    """Replay the archived flip/permutation schedule in train.py for exact vs mean.

    No predictions or network weights are used. Sums of squared per-example
    logit gradients are not squared norms of parameter gradients.
    """
    records = []
    pilot = repo / "experiments/video_kd_pilot"
    for fold, cell in primary.groupby("fold", sort=True):
        low = cell.tier.eq(0).to_numpy()
        common = cell.common.to_numpy()
        view = cell.view.to_numpy()
        n = len(cell)
        for seed in (20261121,20261122,20261123):
            folders = [pilot/"pretrained_teacher/fits"/str(fold)/f"kd_{seed}",
                       pilot/"confidence_tiers/mean_target/fits"/str(fold)/f"mean_{seed}"]
            for folder in folders:
                cfg = json.loads((folder/"done.json").read_text())
                assert cfg["batch"] == 32 and cfg["seed"] == seed
                assert cfg["train_clips"] == n and cfg["epochs"] >= 30
            rng = np.random.default_rng(seed + 10000)
            active, batch_size, flipped = [], [], []
            last = n % 32 or 32
            for _ in range(30):
                order = rng.permutation(n)
                flip = rng.random(n) < .5
                size = np.full(n, 32, dtype=int)
                size[order[-last:]] = last
                batch_size.append(size)
                active.append(common + np.where(flip, -view, view))
                flipped.append(flip)
            delta, batch, flips = map(np.asarray, (active, batch_size, flipped))
            row = dict(fold=fold, seed=seed, last_batch_size=last,
                       batches_per_epoch=(n+31)//32, exposures=delta.size,
                       flipped_exposures=int(flips.sum()))
            for scale, arr in (("exposure",delta),("batchmean",delta/batch)):
                a, s = np.abs(arr), arr**2
                row[scale+"_absolute_sum"] = a.sum()
                row[scale+"_low_absolute_sum"] = a[:,low].sum()
                row[scale+"_squared_sum"] = s.sum()
                row[scale+"_low_squared_sum"] = s[:,low].sum()
                row[scale+"_low_absolute_share"] = a[:,low].sum()/a.sum()
                row[scale+"_low_squared_share"] = s[:,low].sum()/s.sum()
                row[scale+"_singleton_squared_share"] = s[batch==1].sum()/s.sum()
            records.append(row)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    x = pd.concat([components(*record) for record in assignments(args.repo)], ignore_index=True)
    summary = summarize(x, ["reference"])
    summary.to_csv(args.out / "target_overall.csv", index=False)
    for fname, dimensions in {"fold":["fold"], "tier":["tier"], "class_tier":["label","tier"],
                               "fold_class_tier_map":["fold","label","tier","donor_map"]}.items():
        grouped = summarize(x, ["reference", *dimensions])
        for name in ["abs_delta_sum","square_delta_sum"]:
            grouped[name+"_fraction_of_reference"] = grouped[name]/grouped.groupby("reference")[name].transform("sum")
        grouped.to_csv(args.out / f"target_by_{fname}.csv", index=False)
    primary = x[x.reference.eq("mean")].copy()
    assert len(primary)==2772 and primary.groupby("clip").size().eq(3).all()
    replay = sampled_views(primary, args.repo)
    replay.to_csv(args.out/"target_exposure_replay.csv", index=False)
    byfold = []
    for (method, fold), g in x.groupby(["reference","fold"]):
        low = g.tier.eq(0)
        byfold.append(dict(reference=method, fold=fold,
                           low_assignments=int(low.sum()), high_assignments=int((~low).sum()),
                           low_absolute_share=g.loc[low,"abs_d"].sum()/g.abs_d.sum(),
                           low_squared_share=g.loc[low,"square_d"].sum()/g.square_d.sum(),
                           view_squared_share=g.view_sq.sum()/g.square_d.sum()))
    pd.DataFrame(byfold).to_csv(args.out/"target_low_share_by_fold.csv",index=False)
    # Allocate by distinct clips only for concentration checks. Each original
    # clip is weighted by the sum across its three training memberships.
    amounts=primary.groupby(["clip","label","group"]).agg(
        square_delta_sum=("square_d","sum"), abs_delta_sum=("abs_d","sum"),
        low_count=("tier",lambda s: int((s==0).sum())), mean_exact_correct_p=("exact_true_p","mean"))
    amounts=amounts.sort_values("square_delta_sum", ascending=False).reset_index()
    amounts["square_share"] = amounts.square_delta_sum/amounts.square_delta_sum.sum()
    amounts["cum_square_share"] = amounts.square_share.cumsum()
    amounts.to_csv(args.out/"exact_vs_mean_by_clip.csv",index=False)
    tab=amounts.groupby(["label","low_count"]).agg(unique_clips=("clip","size"),square_share=("square_share","sum"))
    tab.to_csv(args.out/"tier_stability_exact_vs_mean.csv")
    extra = dict(assignment_count=len(primary), training_clips=len(amounts), raw_flip_entries=len(primary)*2,
                 min_true_probability=float((primary.exact_true_p-primary.own_view_half_difference.abs()).min()),
                 max_abs_difference_loo_and_inclusive_mean_by_clip_averaged_over_views=float(primary.loo_mean_vs_inclusive_abs.max()),
                 n_clips_changing_tier=int(amounts.low_count.between(1,2).sum()),
                 frac_ss_for_tier_changers=float(amounts.loc[amounts.low_count.between(1,2),"square_share"].sum()),
                 n_for_half_ss=int((amounts.cum_square_share<.5).sum()+1),
                 n_for_80pct_ss=int((amounts.cum_square_share<.8).sum()+1),
                 first_46_clips_ss_share=float(amounts.cum_square_share.iloc[45]),
                 first_92_clips_ss_share=float(amounts.cum_square_share.iloc[91]),
                 view_weighting="Equal raw and flip. The squared target contrast equals the expected squared contrast in one example's positive-class logit derivative at fixed student output. No estimate of influence on AUC or model parameters is implied.",
                 aggregation="Summed over training assignments, not equal outer-fold averages. Each original clip occurs in three outer training sets. Random arms average over maps after accumulating both numerator and denominator.")
    extra["sampled_exposures"] = int(replay.exposures.sum())
    for scale in ("exposure","batchmean"):
        for kind in ("absolute","squared"):
            extra[f"sampled_{scale}_low_{kind}_share"] = float(
                replay[f"{scale}_low_{kind}_sum"].sum()/replay[f"{scale}_{kind}_sum"].sum())
    (args.out/"target_scope.json").write_text(json.dumps(extra,indent=2)+"\n")
    print(summary.to_string(index=False))
    print(tab.to_string())
    print(extra)


if __name__=="__main__":
    main()
