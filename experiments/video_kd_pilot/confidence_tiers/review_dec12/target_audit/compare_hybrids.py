"""Check the archived controls on CPU; score both hybrids only with --runs.

One prospective primary contrast: low_exact minus high_exact on true-label AUC.
The material-group intervals condition on these trained students. Other contrasts
and all other metrics are descriptive. Never treat seed x clip rows as independent.
"""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

ARMS = ("mean", "low_exact", "high_exact", "kd")
CONTRASTS = {
    "low_exact_minus_high_exact": (0, 1, -1, 0),
    "low_main": (-.5, .5, -.5, .5),
    "high_main": (-.5, -.5, .5, .5),
    "interaction": (1, -1, -1, 1),
    "low_exact_minus_mean": (-1, 1, 0, 0),
    "high_exact_minus_mean": (-1, 0, 1, 0),
    "kd_minus_low_exact": (0, -1, 0, 1),
    "kd_minus_high_exact": (0, 0, -1, 1),
    "kd_minus_mean": (-1, 0, 0, 1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--runs", type=Path, help="New hybrid runs directory from hybrid_targets.py")
    parser.add_argument("--out", type=Path, help="New directory for scores")
    parser.add_argument("--draws", type=int, default=2000, help="Number of paired material-group draws")
    args = parser.parse_args()
    if (args.runs is None) != (args.out is None):
        parser.error("Use --runs and --out together or omit both")
    if not __debug__:
        parser.error("Run without -O")
    root = args.repo.resolve()/"experiments/video_kd_pilot/confidence_tiers"
    sys.path.insert(0, str(root))
    from analyze import UNIT, METRICS, SEEDS, bootstrap_weights, score_model
    keys = ["clip", "fold", "label", "group"]
    old = pd.read_csv(root/"predictions.csv.gz").query("source=='rlvs_dev' and method=='kd'")
    teacher = old[keys+["teacher_p"]].drop_duplicates()
    assert len(teacher) == 924 and teacher["clip"].is_unique
    mean = pd.read_csv(root/"mean_target/predictions.csv.gz")
    pieces = [old.drop(columns="teacher_p"), mean]
    methods = ("mean", "kd")
    if args.runs is not None:
        hybrids = pd.read_csv(args.runs/"predictions.csv.gz")
        assert set(hybrids.method) == set(ARMS[1:3])
        pieces.append(hybrids)
        methods = ARMS
    data = pd.concat(pieces, ignore_index=True).merge(teacher, on=keys, how="left", validate="many_to_one")
    assert np.isfinite(data[["p", "margin", "teacher_p"]]).all().all() and data.p.between(0,1).all()
    assert set(data.seed) == set(SEEDS) and set(data.method) == set(methods)
    p = data.pivot(index=UNIT, columns="method", values="p")
    assert p.shape == (2772, len(methods)) and not p.isna().any().any()
    groups, weights = bootstrap_weights("rlvs_dev", data, args.draws)
    scores, draws = [], {}
    for (fold, seed, method), part in data.groupby(["fold", "seed", "method"]):
        values, counts = score_model(part, groups, weights)
        np.testing.assert_allclose(values[0, :2], [100*f1_score(part.label, part.p > .5, average="macro"),
                                                  roc_auc_score(part.label, part.p)], atol=1e-12, rtol=0)
        scores.append(dict(fold=fold, seed=seed, method=method, **dict(zip(METRICS,values[0])), **counts))
        draws[fold, seed, method] = values
    models = pd.DataFrame(scores)
    index = ["fold", "seed", "method"]
    baseline = pd.read_csv(root/"mean_target/model_scores.csv").set_index(index)
    replay = models[models.method.isin(["kd", "mean"])].set_index(index)
    assert len(replay) == 24
    np.testing.assert_allclose(replay[METRICS], baseline.loc[replay.index,METRICS], atol=1e-12, rtol=0)
    averages = models.groupby("method")[METRICS].mean()
    print(averages.to_string())
    if args.runs is None:
        print("Archived controls verified. No hybrid runs supplied.")
        return

    args.out.mkdir(parents=True, exist_ok=False)
    models.to_csv(args.out/"model_scores.csv", index=False)
    averages.to_csv(args.out/"means.csv")
    cube = np.asarray([[[draws[f,s,m] for m in ARMS] for s in SEEDS] for f in range(4)])
    # Keep unaggregated paired contrasts before averaging over the fixed folds and seeds.
    hits = (p > .5).eq(p.index.get_level_values("label"), axis=0)
    changes, effects, records, auc = [], [], [], []
    for name, signs in CONTRASTS.items():
        mat = np.einsum("fsmij,m->fsij", cube, signs)
        for fold, values in enumerate(mat):
            for seed, row in zip(SEEDS, values):
                effects.append(dict(contrast=name, fold=fold, seed=seed, **dict(zip(METRICS,row[0]))))
        avg = mat.mean(axis=(0,1))
        auc.append(avg[:, METRICS.index("auc")])
        for j, metric in enumerate(METRICS):
            if metric == "teacher_rho":
                continue
            x = avg[:,j]
            assert np.isfinite(x).all()
            lo, hi = np.quantile(x[1:], [.025,.975])
            records.append(dict(contrast=name, metric=metric, estimate=x[0], pointwise_lo95=lo, pointwise_hi95=hi,
                                requested_draws=args.draws,
                                valid_draws=len(x)-1,
                                primary=(name == "low_exact_minus_high_exact" and metric == "auc")))
        if "_minus_" in name:
            current, reference = name.split("_minus_")
            for label, part in hits.groupby(level="label"):
                changes.append(dict(current=current, reference=reference, label=label, decisions=len(part),
                                    corrected=int((part[current] & ~part[reference]).sum()),
                                    introduced=int((~part[current] & part[reference]).sum())))
    # Joint, common-width, maximum absolute deviation band for all listed AUC contrasts.
    auc = np.asarray(auc)
    width = np.quantile(np.max(np.abs(auc[:,1:] - auc[:, :1]), axis=0), .95)
    intervals = pd.DataFrame(records)
    mask = intervals.metric.eq("auc")
    intervals.loc[mask, "joint_auc_lo95"] = intervals.loc[mask, "estimate"] - width
    intervals.loc[mask, "joint_auc_hi95"] = intervals.loc[mask, "estimate"] + width
    intervals.to_csv(args.out/"contrasts.csv", index=False)
    paired = pd.DataFrame(effects)
    paired.to_csv(args.out/"paired_fold_seed.csv", index=False)
    folds = paired.groupby(["contrast", "fold"])[["auc", "f1_pp", "nll"]].mean()
    folds["auc_without_fold"] = (folds.groupby(level=0).auc.transform("sum") - folds.auc) / 3
    folds.to_csv(args.out/"fold_effects.csv")
    pd.DataFrame(changes).to_csv(args.out/"class_changes.csv", index=False)
    print(intervals[mask].to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
