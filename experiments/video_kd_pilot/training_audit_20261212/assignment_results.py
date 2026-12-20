"""Reconstruct the paired assignment paths from archived scores. No GPU required."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from collect import KEY, predictions, read_scores
from directions import describe, FIELDS, IDS
from partitions import GRID, SEEDS, split_indices
from regroup import OUT, SCHEMES, read_corrected
from uncertainty import summarize_seed
from verify_archive import verify

ARMS = ["shuffle", "classmean", "mean", "kd"]
SHARED = ["shared0", "shared1", "kd"]


def check_donors():
    d, table = read_corrected()
    donors = pd.read_csv(OUT/"fresh_donors.csv.gz")
    cells = donors.groupby(IDS)
    assert len(cells) == 120
    for (s, f, seed), rows in cells:
        assert s in SCHEMES and f in range(4) and seed in SEEDS[6:]
        tr, _ = split_indices(d, table, s, f)
        np.testing.assert_array_equal(rows.row, tr)
        np.testing.assert_array_equal(np.sort(rows.donor), tr)
        assert (rows.donor != rows.row).all()
        np.testing.assert_array_equal(d.label.iloc[tr], d.label.iloc[rows.donor])


def check_inputs(stages):
    checks = []
    for stage in stages:
        result = verify(stage, OUT)
        loss = pd.read_csv(OUT/f"checks_{stage}.csv")
        runs = pd.read_csv(OUT/f"runs_{stage}.csv")
        columns = KEY + ["target"]
        pd.testing.assert_frame_equal(loss[columns], runs[columns])
        assert len(loss) == result["models"] and loss.absolute_error.lt(2e-5).all()
        assert (loss.error_with_exact > loss.absolute_error).all()
        result["max_loss_error"] = loss.absolute_error.max()
        checks.append(result)
    return pd.DataFrame(checks)


def assignment_rows(primary, old):
    rows = pd.concat([primary[primary.arm=="kd"], old[old.arm.isin(["shuffle","mean"])],
                      read_scores(OUT,"classmean"), read_scores(OUT,"fresh")], ignore_index=True)
    assert rows.loc[rows.stage=="fresh","seed"].isin(SEEDS[6:]).all()
    rows["arm"] = rows.arm.replace({"redraw":"shuffle"})
    return rows


def shared_rows(primary):
    return pd.concat([primary[primary.arm=="kd"], read_scores(OUT,"shared0"),
                      read_scores(OUT,"shared1")], ignore_index=True)


def paired_scores(rows, methods):
    assert (rows.order == rows.seed).all()
    keys = IDS + ["epoch","arm"]
    expected = pd.MultiIndex.from_product([list(SCHEMES),range(4),SEEDS,GRID,methods],names=keys)
    x = rows.set_index(keys, verify_integrity=True)[FIELDS]
    pd.testing.assert_index_equal(x.index.sort_values(),expected.sort_values())
    assert np.isfinite(x.to_numpy()).all()
    return x.unstack("arm").sort_index()


def summarize(x, methods=ARMS):
    steps = list(zip(methods[1:],methods))
    pairs = steps + [("kd",a) for a in reversed(methods[:-2])]
    means, effects, by_seed = [], [], []
    for cohort, seeds in (("first",SEEDS[:6]),("second",SEEDS[6:]),("all",SEEDS)):
        group = x.loc[x.index.get_level_values("seed").isin(seeds)]
        periods = {str(e):group.xs(e,level="epoch") for e in GRID}
        periods["mid"] = (periods["15"] + periods["20"]) / 2
        periods["mid_minus_30"] = periods["mid"] - periods["30"]
        for when, part in periods.items():
            arms = {a:part.xs(a, axis=1, level="arm") for a in methods}
            for arm, frame in arms.items():
                means.append(dict(cohort=cohort, period=when, arm=arm, n=len(frame), **frame.mean()))
            diffs = {a+"-"+b:arms[a]-arms[b] for a,b in pairs}
            np.testing.assert_allclose(sum(diffs[a+"-"+b] for a,b in steps),
                                       diffs["kd-"+methods[0]], atol=1.e-12, rtol=0)
            for name, delta in diffs.items():
                seed_means = delta.groupby("seed").mean()
                if cohort == "all":
                    by_seed.append(seed_means.reset_index().assign(period=when, contrast=name))
                for row in describe(cohort, name, when, delta):
                    stats = summarize_seed(seed_means[row["metric"]].to_numpy())
                    effects.append({k:row[k] for k in ("design","epoch","contrast","metric","estimate",
                        "seed_better","seed_n","split_better","split_n","fold_better","fold_n")} |
                        {k:stats[k] for k in ("seed_t_low","seed_t_high")})
    effects = pd.DataFrame(effects).rename(columns={"design":"cohort","epoch":"period"})
    return pd.DataFrame(means), effects, pd.concat(by_seed, ignore_index=True)


def final_errors(x, baseline):
    """Split exact minus tier mean log loss by decision, preserving equal model weights."""
    d, _ = read_corrected()
    kd = predictions(OUT, "primary")
    rows = []
    stages = ("mechanism", "fresh") if baseline == "mean" else ("shared1",)
    for stage in stages:
        for (s, f, seed, order, arm), (ids, b) in predictions(OUT, stage).items():
            if arm != baseline:
                continue
            va, e = kd[s, f, seed, order, "kd"]
            np.testing.assert_array_equal(va, ids)
            truth = d.label.to_numpy()[ids]
            margins = np.stack([b[GRID.index(30)], e[GRID.index(30)]])
            correct = (margins > 0) == truth
            status = 2 * correct[0] + correct[1]
            wrong_margin = margins * (1 - 2 * truth)
            losses = np.logaddexp(0, wrong_margin)
            for i, name in enumerate(("both_wrong", "rescue", "lost", "both_right")):
                mask = status == i
                diff = (losses[1,mask] - losses[0,mask]).sum() / len(ids)
                # A wrong-class probability of at least 90% means odds of at least 9:1.
                sure_b, sure_e = (wrong_margin[:,mask] >= np.log(9)).sum(axis=1)
                rows.append(dict(scheme=s, fold=f, seed=seed, status=name, n=mask.sum(),
                                 mean_sure_wrong=sure_b, kd_sure_wrong=sure_e, delta=diff))
    cells = pd.DataFrame(rows)
    endpoint = x.xs(30, level="epoch")["nll"]
    np.testing.assert_allclose(cells.groupby(IDS).delta.sum(), endpoint.kd - endpoint[baseline],
                               atol=1.e-10, rtol=0)
    assert cells.n.sum() == len(d) * len(SEEDS) * len(SCHEMES)
    return cells.groupby(["seed","status"], as_index=False).agg(
        n=("n","sum"), mean_sure_wrong=("mean_sure_wrong","sum"),
        kd_sure_wrong=("kd_sure_wrong","sum"), delta=("delta","mean"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", action="store_true", help="check shared tables and per-clip tier bits")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        primary = read_scores(OUT,"primary")
        if args.shared:
            from shared_targets import prepare, STAGES
            prepare()
            prefix, methods = "shared", SHARED
            checks = check_inputs(STAGES)
            rows = shared_rows(primary)
        else:
            check_donors()
            prefix, methods = "assignment", ARMS
            checks = check_inputs(("classmean","fresh"))
            rows = assignment_rows(primary, read_scores(OUT,"mechanism"))
        x = paired_scores(rows, methods)
        means, effects, seeds = summarize(x, methods)
        for name, frame in (("verification",checks), ("means",means), ("effects",effects),
                            ("seeds",seeds), ("errors",final_errors(x,methods[-2]))):
            frame.to_csv(OUT/f"{prefix}_{name}.csv", index=False)
        print(checks.to_string(index=False))
        print(effects.query("metric=='f1' and period in ['mid','30']").round(5).to_string(index=False))
