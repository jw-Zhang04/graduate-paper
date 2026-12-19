"""Use the original group bootstrap to anchor each fixed epoch-30 comparison at CE."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from analyze import METHODS, METRICS, bootstrap_weights, score_model


def main():
    data = pd.read_csv(ROOT / "predictions.csv.gz")
    sources = pd.read_csv(ROOT / "analysis/means.csv").set_index(["source", "family"])
    rows = []
    for source, sub in data.groupby("source"):
        groups, weights = bootstrap_weights(source, sub, 2000)
        if source == "rlvs_dev":
            keys = ["fold", "group", "label", "clip"]
            t = sub[keys + ["teacher_p"]].drop_duplicates()
            extra = [pd.read_csv(ROOT / m / "predictions.csv.gz").merge(t, on=keys, how="left", validate="m:1")
                     for m in ("student_order", "mean_target")]
            sub = pd.concat([sub] + extra, ignore_index=True)
        families = {}
        for (_, _, method), part in sub.groupby(["fold", "seed", "method"]):
            assert part.teacher_p.notna().all()
            families.setdefault(METHODS.get(method, method), []).append(score_model(part, groups, weights)[0])
        means = {k: np.mean(v, axis=0) for k, v in families.items()}
        for family, values in means.items():
            assert len(families[family]) == (36 if family in ("tier", "shuffle") else 12)
            if (source, family) in sources.index:
                np.testing.assert_allclose(values[0], sources.loc[(source, family), METRICS].to_numpy(), atol=1e-12)
            for i, metric in enumerate(METRICS[:6]):
                scale = 100 if metric in ("auc", "accuracy", "recall0", "recall1") else 1
                diff = scale * (values[:, i] - means["ce"][:, i])
                lo, hi = np.quantile(diff[1:], [.025, .975])
                rows.append(dict(source=source, family=family, metric=metric, mean=values[0, i]*scale,
                                 delta_vs_ce=diff[0], lo=lo, hi=hi, valid=len(diff)-1))
    (HERE / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(HERE / "results/ce_baselines.csv", index=False, float_format="%.9g")
    # The CE checkpoints are the shared reference between the two archives.
    # Only LS and CE are imported from the older experiment. Its KD teacher differs.
    models = pd.read_csv(ROOT / "analysis/model_scores.csv").query(
        "source == 'rlvs_dev' and family in ['kd', 'ce']")
    development = []
    for fold, seed in models[["fold", "seed"]].drop_duplicates().values:
        for method in ("ce", "ls"):
            curve = ROOT.parent / f"epoch_threshold_review/fits/{fold}/{method}_{seed}/development.csv"
            score = pd.read_csv(curve).query("epoch == 30")
            assert len(score) == 1
            row = score.iloc[0]
            development.append(dict(fold=fold, seed=seed, method=method, f1_pp=100*row.val_f1,
                                    auc=row.auc*100, nll=row.val_nll))
    arch = pd.DataFrame(development)
    aligned = arch.query("method=='ce'").merge(models.query("method=='ce'"), on=["fold", "seed"], validate="1:1")
    assert len(aligned) == 12
    np.testing.assert_allclose(aligned.f1_pp_x, aligned.f1_pp_y, atol=1e-10, rtol=0)
    np.testing.assert_allclose(aligned.auc_x, 100*aligned.auc_y, atol=1e-10, rtol=0)
    np.testing.assert_allclose(aligned.nll_x, aligned.nll_y, atol=1e-6, rtol=0)
    kd = models.query("method=='kd'")[arch.columns].copy()
    kd["auc"] *= 100
    pd.concat([arch, kd]).sort_values(["fold","seed","method"]).to_csv(
        HERE / "results/ce_ls_kd_epoch30.csv", index=False, float_format="%.10g")
    dev = data.query("source == 'rlvs_dev' and method in ['kd','ce']")
    changes = []
    for fold, sub in dev.groupby("fold"):
        p = sub.pivot(index=["seed","clip","label","group"], columns="method", values="p")
        assert p.notna().all().all()
        hit = (p > .5).eq(p.index.get_level_values("label"), axis=0)
        m = models[models.fold.eq(fold)].groupby("method")[["f1_pp","auc","fp","fn"]].mean()
        diff = m.loc["kd"] - m.loc["ce"]
        rec = dict(fold=fold, delta_f1_pp=diff.f1_pp, delta_auc_pp=diff.auc*100)
        for y, tag in [(0, "fp"), (1, "fn")]:
            sel = hit.xs(y, level="label")
            fixed, added = (sel.kd & ~sel.ce).sum(), (~sel.kd & sel.ce).sum()
            rec.update({tag+"_fixed": fixed, tag+"_added": added, tag+"_net_reduction": fixed-added})
            np.testing.assert_allclose(fixed-added, -3*diff[tag], atol=1e-10)
        rec["net_correct"] = rec["fp_net_reduction"] + rec["fn_net_reduction"]
        changes.append(rec)
    pd.DataFrame(changes).to_csv(HERE / "results/kd_ce_fold_changes.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
