"""Rebuild targets from training members only and audit their numerical changes."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
TIERS = HERE.parent
PILOT = TIERS.parent
RESULTS = HERE / "independent"
MAPS = ("11231", "11232", "11233")
SEEDS = (20261121, 20261122, 20261123)


def split(plan, q, divisor):
    """Minimize within-cell SSE over contiguous cuts if divisor is None."""
    low = np.zeros(len(plan), dtype=bool)
    for label, ix in plan.groupby("label").indices.items():
        order = ix[np.argsort((2 * label - 1) * q[ix].mean(1), kind="stable")]
        if divisor:
            k = len(order) // divisor
        else:
            x = q[order]
            def sse(part):
                return np.square(part - part.mean(0)).sum()
            k = min(range(2, len(x) - 1), key=lambda j: sse(x[:j]) + sse(x[j:]))
        low[order[:k]] = True
    return low


def other_means(plan, q, low):
    out = np.empty_like(q)
    for ix in plan.groupby(["label", low]).indices.values():
        assert len(ix) > 1
        out[ix] = (q[ix].sum(0) - q[ix]) / (len(ix) - 1)
    return out


def rebuild(fold):
    plan = pd.read_csv(TIERS / "mappings" / f"fold{fold}.csv").set_index("clip")
    original = pd.read_csv(PILOT / "pretrained_teacher/teacher_logits.csv.gz")
    orig = original.query("fold == @fold and clip_fold >= 0 and clip_fold != @fold").set_index("clip")
    cols = ["label", "group", "clip_fold", "raw", "flip"]
    assert plan.index.is_unique and set(plan.index) == set(orig.index)
    pd.testing.assert_frame_equal(plan[cols], orig.loc[plan.index, cols], atol=1e-13, rtol=0)
    margins = plan[["raw", "flip"]].to_numpy()
    q = expit(margins / 2)
    low = split(plan, q, 2)
    np.testing.assert_array_equal(low, plan.tier == 0)
    mean = other_means(plan, q, low)
    previous = pd.read_csv(TIERS / "mean_target" / f"targets_fold{fold}.csv").set_index("clip")
    np.testing.assert_allclose(mean, previous.loc[plan.index, ["raw_p_T2", "flip_p_T2"]], atol=1e-14, rtol=0)
    m = 2 * logit(mean)
    targets = dict(kd=margins, mean=m, low=np.where(low[:, None], margins, m),
                   high=np.where(low[:, None], m, margins))
    receipt = pd.read_csv(HERE / "target_audit" / f"hybrid_fold{fold}.csv",
                          float_precision="round_trip").set_index("clip").loc[plan.index]
    for arm, exact in (("low", low), ("high", ~low)):
        np.testing.assert_array_equal(targets[arm][exact], margins[exact])
        np.testing.assert_array_equal(targets[arm][~exact], m[~exact])
        other = receipt[[f"{arm}_exact_raw", f"{arm}_exact_flip"]].to_numpy()
        np.testing.assert_array_equal(targets[arm].astype("f4"), other.astype("f4"))
    return plan, targets


def donor_indices(plan, donors, within):
    ix = plan.index.get_indexer(donors)
    ids = np.arange(len(plan))
    assert (np.sort(ix) == ids).all() and (ix != ids).all()
    for col in ["label", "tier"] if within else ["label"]:
        np.testing.assert_array_equal(plan[col].to_numpy()[ix], plan[col])
    return ix


def main():
    RESULTS.mkdir(exist_ok=True)
    rows, changes, clips, replay = [], [], [], []
    for fold in range(4):
        plan, targets = rebuild(fold)
        q = expit(targets["kd"] / 2)
        low = plan.tier.to_numpy() == 0
        truth = np.where(plan.label.to_numpy()[:, None] == 1, q, 1 - q)
        np.testing.assert_allclose(truth.mean(1), plan.true_p_T2, atol=1e-14, rtol=0)
        for rule, divisor in (("median", 2), ("quarter", 4), ("min_sse", None)):
            band = split(plan, q, divisor)
            diff = q - other_means(plan, q, band)
            for label, ix in plan.groupby("label").indices.items():
                rows.append(dict(fold=fold, label=label, rule=rule, n=len(ix), low=int(band[ix].sum()),
                                 fraction=band[ix].mean(), loo_sse=np.square(diff[ix]).sum()))
        shuffle = pd.read_csv(PILOT / "grouped_v2/rlvs_full" / str(fold) / "donors.csv").set_index("clip")
        rank = pd.read_csv(TIERS / "student_order/mappings" / f"fold{fold}.csv").set_index("clip")
        alternatives = {"mean": [expit(targets["mean"] / 2)],
                        "rank": [q[donor_indices(plan, rank.loc[plan.index, "donor_clip"], True)]],
                        "tier": [q[donor_indices(plan, plan[key], True)] for key in MAPS],
                        "shuffle": [q[donor_indices(plan, shuffle.loc[plan.index, key], False)] for key in MAPS]}
        for method, probs in alternatives.items():
            delta = np.array(probs) - q
            for tier, mask in enumerate([low, ~low]):
                a = delta[:, mask]
                changes.append(dict(fold=fold, method=method, tier=tier, members=mask.sum(),
                                    truth_sum=truth[mask].sum(), abs_sum=np.abs(a).sum()/len(probs),
                                    sse=np.square(a).sum()/len(probs)))
        square = np.square(q - alternatives["mean"][0])
        clips.append(plan[["label", "group"]].assign(sse=square.sum(1)))
        for seed in SEEDS:
            rng = np.random.default_rng(seed + 10000)
            sums = np.zeros(2)
            for epoch in range(30):
                order = rng.permutation(len(plan))
                flip = rng.random(len(plan)) < .5
                values = square[order, flip[order].astype(int)]
                sums += [values[low[order]].sum(), values[~low[order]].sum()]
            replay.append(dict(fold=fold, seed=seed, views=30*len(plan), low_sse=sums[0], high_sse=sums[1]))
    cells = pd.DataFrame(rows)
    original = pd.read_csv(HERE / "results/resolution_by_class.csv").rename(columns={"share": "fraction"})
    keys = ["fold", "label", "rule"]
    pd.testing.assert_frame_equal(cells.set_index(keys).sort_index(),
                                  original[cells.columns].set_index(keys).sort_index(), rtol=0, atol=1e-12)
    cells.to_csv(RESULTS / "resolution_by_class.csv", index=False)
    print(cells.groupby("rule").loo_sse.sum())
    table = pd.DataFrame(changes).groupby(["method", "tier"]).sum().drop(columns="fold")
    table["mean_true"] = table.truth_sum / (2 * table.members)
    table["mae"] = table.abs_sum / (2 * table.members)
    for col in ("abs_sum", "sse"):
        table[col + "_share"] = table[col] / table.groupby(level=0)[col].transform("sum")
    reported = pd.read_csv(HERE / "target_audit/target_by_tier.csv").set_index(["reference", "tier"])
    np.testing.assert_allclose(table[["mae", "abs_sum_share", "sse_share"]],
                               reported.loc[table.index, ["mean_abs_target_delta",
                                             "abs_delta_sum_fraction_of_reference",
                                             "square_delta_sum_fraction_of_reference"]], rtol=0, atol=1e-13)
    table.to_csv(RESULTS / "changes.csv")
    print(table.round(6).to_string())
    by_clip = pd.concat(clips).groupby(["clip", "label", "group"]).sse.agg(["size", "sum"]).sort_values("sum", ascending=False)
    assert len(by_clip) == 924 and by_clip["size"].eq(3).all()
    by_clip["cumulative_share"] = by_clip["sum"].cumsum() / by_clip["sum"].sum()
    reference = pd.read_csv(HERE / "target_audit/exact_vs_mean_by_clip.csv").set_index(["clip","label","group"])
    np.testing.assert_allclose(by_clip["sum"], 2*reference.loc[by_clip.index, "square_delta_sum"], rtol=0, atol=1e-13)
    by_clip.to_csv(RESULTS / "exact_vs_mean_by_clip.csv")
    draws = pd.DataFrame(replay)
    check = pd.read_csv(HERE / "target_audit/target_exposure_replay.csv").set_index(["fold","seed"])
    check = check.loc[draws.set_index(["fold","seed"]).index]
    np.testing.assert_allclose(draws.low_sse, check.exposure_low_squared_sum, atol=1e-12, rtol=0)
    np.testing.assert_allclose(draws.low_sse + draws.high_sse, check.exposure_squared_sum, atol=1e-12, rtol=0)
    draws.to_csv(RESULTS / "views.csv", index=False)
    print("Half SSE at", 1 + (by_clip.cumulative_share < .5).sum(), "clips. Views", draws.views.sum(),
          "low share", draws.low_sse.sum() / (draws.low_sse + draws.high_sse).sum())


if __name__ == "__main__":
    main()
