"""Post hoc CE-reference sensitivity of within-fold ROC-AUC differences, in points."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from analyze import SEEDS, MAPS, bootstrap_weights, SUPPORT

OUT = HERE / "results"
N = 20000
RNG = 12122026


def divide(x, y):
    return np.divide(x, y, where=y > 0, out=np.full(x.shape, np.nan))


def fold_scores(rows, groups, draws, dev):
    p = rows.pivot(index=["label", "group", "clip"], columns=["method", "seed"], values="p")
    assert p.notna().all().all() and set(p.columns.get_level_values(1)) == set(SEEDS)
    pos, neg = p.loc[1], p.loc[0]
    i, j = np.indices((len(pos), len(neg))).reshape(2, -1)
    pg, ng = (groups.get_indexer(s.index.get_level_values("group")) for s in (pos, neg))
    assert pg.min() >= 0 and ng.min() >= 0
    cells, ids = np.unique(pg[i] * len(groups) + ng[j], return_inverse=True)
    wt = (draws[:, cells // len(groups)] * draws[:, cells % len(groups)]).astype(float)

    def total(mat):
        if mat.ndim == 1:
            return wt @ np.bincount(ids, weights=mat)
        return wt @ np.column_stack([np.bincount(ids, weights=v) for v in mat.T])

    def score(method):
        z = p[method].loc[:, list(SEEDS)]
        diff = z.loc[1].to_numpy()[i] - z.loc[0].to_numpy()[j]
        return (diff > 0) + .5 * (diff == 0)

    ce, kd = score("ce"), score("kd")
    ref = {m: np.mean([score(m + str(a)) for a in MAPS], axis=0) for m in ("shuffle", "tier")}
    if dev:
        ref.update(mean=score("mean"), rank=score("rank"))
    pairs = total(np.ones(len(i)))
    assert pairs.min() > 0
    # An exact tie in any model is not a strict consensus. Report its impact separately.
    reverse = (ce == 0).all(axis=1)
    correct = (ce == 1).all(axis=1)
    split = (ce == 0).any(axis=1) & (ce == 1).any(axis=1)
    uncertain = ~(reverse | correct)
    strata = dict(reverse=reverse, correct=correct, uncertain=uncertain,
                  split=split, tie_only=uncertain & ~split)
    # Drop the evaluated seed from both CE reference columns. No fractional tie allocation here.
    a, b = np.roll(ce, 1, axis=1), np.roll(ce, -1, axis=1)
    other = dict(other_two_reverse=(a == 0) & (b == 0), other_two_correct=(a == 1) & (b == 1),
                 other_two_split=((a == 0) & (b == 1)) | ((b == 0) & (a == 1)),
                 other_two_tie=(a == .5) | (b == .5))
    assert np.all(sum(other.values()) == 1)
    stats = {}
    contrasts = {"kd-" + k: kd - v for k, v in ref.items()}
    if dev:
        contrasts.update({"rank-mean": ref["rank"] - ref["mean"],
                          "rank-tier": ref["rank"] - ref["tier"]})
    for name, d in contrasts.items():
        mean = d.mean(axis=1)
        s = dict(overall=total(mean) / pairs)
        for key, mask in strata.items():
            den = total(mask)
            num = total(mean * mask)
            s[key + "_share"] = den / pairs
            s[key + "_contrib"] = num / pairs
            s[key + "_cond"] = divide(num, den)
        for key, mask in other.items():
            den = total(mask)
            num = total(d * mask)
            s[key + "_share"] = den.mean(axis=1) / pairs
            s[key + "_contrib"] = num.mean(axis=1) / pairs
            s[key + "_cond"] = divide(num, den).mean(axis=1)
        for partition in (["reverse", "correct", "uncertain"], ["reverse", "correct", "split", "tie_only"], other):
            np.testing.assert_allclose(sum(s[k + "_contrib"] for k in partition), s["overall"], atol=1e-12)
        # Fix CE_j and vary which paired KD and control seed supplies the difference.
        cross = (d.sum(axis=1, keepdims=True) - d) / 2
        for key, mask in (("wrong", 1 - ce), ("right", ce)):
            den = total(mask)
            for lab, val in (("same", d), ("cross", cross)):
                s[lab + "_" + key] = divide(total(val * mask), den).mean(axis=1)
        for lab in ("same", "cross"):
            s[lab + "_gap"] = s[lab + "_wrong"] - s[lab + "_right"]
        s["gap_interaction"] = s["same_gap"] - s["cross_gap"]
        s["same_minus_cross_wrong"] = s["same_wrong"] - s["cross_wrong"]
        s["other_split_minus_correct"] = s["other_two_split_cond"] - s["other_two_correct_cond"]
        if dev and name == "kd-mean":
            old = pd.read_csv(ROOT / "mean_target/fold_cases/seed_results.csv")
            archive = old[old.fold.eq(rows.fold.iloc[0])].sort_values("seed")
            np.testing.assert_allclose(d.mean(axis=0), archive.auc_gain, atol=1e-12)
            for key in ("wrong", "right"):
                np.testing.assert_allclose(s["same_" + key][0], archive["delta_ce_" + key].mean(), atol=1e-12)
        stats.update({(name, key): v * 100 for key, v in s.items()})
    return stats, len(i)


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "predictions.csv.gz")
    extra = [pd.read_csv(ROOT / path / "predictions.csv.gz") for path in ("student_order", "mean_target")]
    summary, detail, joint = [], [], []
    for source in SUPPORT:
        dev = source == "rlvs_dev"
        rows = data[data.source == source]
        if dev:
            rows = pd.concat([rows] + extra, ignore_index=True)
        groups, weights = bootstrap_weights(source, rows, N, RNG)
        folds, counts = [], []
        for fold, part in rows.groupby("fold"):
            assert fold == len(folds)
            table, n = fold_scores(part, groups, weights, dev)
            folds.append(table)
            counts.append(n)
            for (ref, metric), draws in table.items():
                detail.append(dict(source=source, contrast=ref, fold=fold, pairs=n, metric=metric, point=draws[0]))
        assert len(folds) == 4
        for key in folds[0]:
            values = np.mean([f[key] for f in folds], axis=0)
            valid = values[1:][np.isfinite(values[1:])]
            bounds = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
            summary.append(dict(source=source, contrast=key[0], metric=key[1], point=values[0],
                                lo=bounds[0], hi=bounds[1], nonempty=len(valid), both_classes=len(weights)-1))
        if dev:
            assert sum(counts) == 48840
            # Same draws for all comparisons. Form a single exploratory family of 18.
            keys = [k for k in folds[0] if k[1] in {"cross_wrong", "cross_gap", "gap_interaction"}]
            assert len(keys) == 18
            panel = np.column_stack([np.mean([f[k] for f in folds], axis=0) for k in keys])
            boot = panel[1:][np.isfinite(panel[1:]).all(axis=1)]
            sd = boot.std(axis=0, ddof=1)
            radius = np.quantile(np.max(np.abs((boot - panel[0]) / sd), axis=1), .95) * sd
            for (contrast, metric), v, r in zip(keys, panel[0], radius):
                joint.append(dict(contrast=contrast, metric=metric, point=v, lo=v-r, hi=v+r,
                                  nonempty=len(boot), n_contrasts=len(keys)))
    pd.DataFrame(joint).to_csv(OUT / "stability_joint_dev.csv", index=False, float_format="%.9g")
    pd.DataFrame(summary).to_csv(OUT / "stability_summary.csv", index=False, float_format="%.9g")
    pd.DataFrame(detail).to_csv(OUT / "stability_folds.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
