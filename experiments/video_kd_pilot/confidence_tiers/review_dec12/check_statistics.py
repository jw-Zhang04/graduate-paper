"""Independent group-pair evaluation and explicit reference-seed enumeration."""
from itertools import product
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from targets import HERE, TIERS, RESULTS, SEEDS
sys.path.insert(0, str(TIERS))
from analyze import bootstrap_weights

METRICS = ["auc", "f1_pp", "nll"]
PRIMARY = "low_exact_minus_high_exact"


def credits(z, y):
    return (1 + np.sign(z[y == 1, None] - z[y == 0])) / 2


def verify_difficulty(rows):
    references = []
    for fold, part in rows.groupby("fold"):
        m = part.pivot(index=["label","clip"], columns=["method","seed"], values="margin")
        y = m.index.get_level_values("label").to_numpy()
        scores = {k: credits(v.to_numpy(), y) for k, v in m.items()}
        for a, b in [("kd","mean"), ("kd","rank"), ("rank","mean")]:
            for seed, ref in product(SEEDS, repeat=2):
                diff = scores[a, seed] - scores[b, seed]
                easy = scores["ce", ref]
                gap = np.average(diff, weights=1-easy) - np.average(diff, weights=easy)
                references.append(dict(contrast=a+"-"+b, fold=fold, seed=seed, ref_seed=ref,
                                       metric="same_gap" if seed == ref else "cross_gap", gap_pp=gap*100))
    ref = pd.DataFrame(references)
    k = ["contrast", "fold", "metric"]
    summary = ref.groupby(k).gap_pp.mean()
    report = pd.read_csv(HERE / "results/stability_folds.csv").query("source=='rlvs_dev'").set_index(k)
    np.testing.assert_allclose(summary, report.loc[summary.index, "point"], atol=1e-7, rtol=0)
    ref.to_csv(RESULTS / "difficulty_by_seed.csv", index=False)


def grouped_scores(part, groups, weights):
    # Direct all-pairs sums, independent of the midrank code used by score_model.
    y, z = part.label.to_numpy(), part.margin.to_numpy()
    ids = groups.get_indexer(part.group)
    assert min(ids) >= 0
    active, ix = np.unique(ids, return_inverse=True)
    w = weights[:, active].astype(float)
    k = len(active)
    cells = np.bincount(4*ix + 2*y + (z > 0), minlength=4*k).reshape(k, 4)
    tn, fp, fn, tp = (w @ cells).T
    f1 = 100*(tn/(2*tn+fp+fn) + tp/(2*tp+fp+fn))
    positions = ix[y==1, None]*k + ix[y==0]
    wins = np.bincount(positions.ravel(), weights=credits(z, y).ravel(), minlength=k*k).reshape(k,k)
    auc = ((w @ wins)*w).sum(1) / ((tp+fn)*(tn+fp))
    loss = np.bincount(ix, weights=np.logaddexp(0., (1-2*y)*z))
    return np.column_stack((auc, f1, (w @ loss)/(tp+fn+tn+fp)))


def compare(data, n, contrasts):
    groups, weights = bootstrap_weights("rlvs_dev", data, n)
    results = []
    for a, b in contrasts:
        delta = np.zeros((len(weights), len(METRICS)))
        for method, sign in ((a, 1), (b, -1)):
            part = data[data.method == method]
            assert len(part) == 2772 and not part.duplicated(["seed", "clip"]).any()
            for _, model in part.groupby(["fold", "seed"]):
                delta += sign * grouped_scores(model, groups, weights) / 12
        for metric, vec in zip(METRICS, delta.T):
            lo, hi = np.quantile(vec[1:], [.025, .975])
            results.append(dict(contrast=a+"_minus_"+b, requested=n, valid=len(weights)-1,
                                metric=metric, delta=vec[0], lo=lo, hi=hi))
    return pd.DataFrame(results)


def main():
    arch = pd.read_csv(TIERS / "predictions.csv.gz").query("source=='rlvs_dev' and method in ['kd','ce']")
    data = pd.concat([arch, pd.read_csv(HERE / "hybrid_runs/predictions.csv.gz"),
                      pd.read_csv(RESULTS / "ls_predictions.csv.gz"),
                      pd.read_csv(TIERS / "mean_target/predictions.csv.gz"),
                      pd.read_csv(TIERS / "student_order/predictions.csv.gz")], ignore_index=True)
    assert data.groupby(["clip", "group", "fold", "label", "seed"]).method.nunique().eq(7).all()
    verify_difficulty(data)
    pairs = [("low_exact", "high_exact")]
    audit = pd.concat([compare(data, 2000, pairs + [("kd","ce"), ("kd","ls"), ("ls","ce")]),
                       compare(data, 20000, pairs)])
    pro = pd.read_csv(HERE / "results/ce_baselines.csv").query("source=='rlvs_dev' and family=='kd'").set_index("metric")
    p0 = pd.read_csv(HERE / "hybrid_scores/contrasts.csv").query("primary or contrast==@PRIMARY").set_index("metric")
    for row in audit.itertuples():
        if row.contrast == PRIMARY and row.requested == 20000:
            ref = p0.loc[row.metric, ["estimate","pointwise_lo95","pointwise_hi95"]]
            np.testing.assert_allclose([row.delta, row.lo, row.hi], ref.astype(float), atol=1e-12, rtol=0)
        if row.contrast == "kd_minus_ce":
            ref = pro.loc[row.metric, ["delta_vs_ce","lo","hi"]].astype(float)
            np.testing.assert_allclose([row.delta, row.lo, row.hi], ref / (100 if row.metric=="auc" else 1),
                                       atol=1e-8, rtol=0)
    audit.to_csv(RESULTS / "paired_check.csv", index=False)
    print(audit.to_string(index=False))
    scores = pd.read_csv(RESULTS / "checked_endpoints.csv")
    p = scores.pivot(index=["fold","seed"], columns="method", values="auc")
    delta = 100*(p.low_exact - p.high_exact)
    influence = delta.rename("auc_pp").reset_index()
    influence["excluding_pair_pp"] = (delta.sum() - influence.auc_pp) / (len(delta)-1)
    for key in ["seed","fold"]:
        influence["excluding_"+key+"_pp"] = (delta.sum() - influence.groupby(key).auc_pp.transform("sum")) / (
            len(delta) - influence.groupby(key).auc_pp.transform("size"))
    influence.to_csv(RESULTS / "influence.csv", index=False)
    print(influence.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
