"""Evaluate the same held recordings when the user was in / out of the fitting pool."""
import argparse

import numpy as np
import pandas as pd
from scipy.special import softmax

from inputs import HERE

METRICS = ["f1", "nll", "cos", "mse"]
CONTRASTS = [("E", "D"), ("H", "D"), ("E", "H"), ("E", "SU"), ("SU", "D"),
             ("E", "CE"), ("D", "CE"), ("H", "CE")]


def check_targets(path):
    """Independently check the archived fold members and the two interventions."""
    index = pd.read_csv(path/"index.csv")
    assert index.groupby("person").fold.nunique().eq(1).all()
    assert index.groupby(["person", "y", "trial"])["eval"].nunique().eq(1).all()
    fit = index[~index["eval"]]
    ledger = pd.read_csv(path/"teachers.csv", keep_default_na=False)
    for row in ledger.itertuples():
        held = [int(x) for x in row.student_exclusions.split(",") if x]
        assert row.scored_fold not in held
        exclude = held + [row.scored_fold]
        assert row.fit_windows == (~fit.fold.isin(exclude)).sum()
        assert row.scored_windows == ((index.fold == row.scored_fold) & (index["eval"] == (not held))).sum()
    rows = []
    with np.load(path/"targets.npz", allow_pickle=False) as archive:
        for h in sorted(fit.fold.unique()):
            tr = fit[fit.fold != h].reset_index(drop=True)
            y = tr.y.to_numpy()
            e = archive[f"e_{h}"]
            d = pd.DataFrame(e).groupby(y).transform("mean").to_numpy()
            idx = np.arange(len(y))
            p, avg = e[idx,y], d[idx,y]
            total = (e*np.log(e/d)).sum(1)
            truth = p*np.log(p/avg) + (1-p)*np.log((1-p)/(1-avg))
            assert (total >= truth-1e-12).all()
            for seed in [9101,9102,9103,9201,9202,9203]:
                order = archive[f"su_{h}_{seed}"]
                np.testing.assert_array_equal(np.sort(order), idx)
                np.testing.assert_array_equal(tr[["person","y","fold"]], tr.iloc[order][["person","y","fold"]])
                assert (idx != order).all()
                tv = np.abs(e-e[order]).sum(1)/2
                rows.append([h, seed, len(tr), total.mean(), truth.mean(),
                             (total-truth).mean(), tv.mean(), (tv > 1e-12).sum()])
    pd.DataFrame(rows, columns="h seed n kl_total kl_truth kl_other su_tv su_changed".split()
                 ).to_csv(path/"target_checks.csv", index=False)


def metrics(z, q, y):
    """Leading axes index models. Only the last two axes are windows and classes."""
    cls = np.eye(q.shape[1])
    truth = cls[y]
    pred = cls[z.argmax(-1)]
    f1 = (200*(pred*truth).sum(-2) / np.maximum(1, pred.sum(-2)+truth.sum(0))).mean(-1)
    nll = (np.logaddexp.reduce(z, axis=-1) - (z*truth).sum(-1)).mean(-1)
    p = softmax(z/2, axis=-1)
    q = q.copy()
    for label in np.unique(y):
        rows = y == label
        assert rows.sum() >= 2
        p[..., rows, :] -= p[..., rows, :].mean(-2, keepdims=True)
        q[rows] -= q[rows].mean(0)
    axes = (-2, -1)
    denom = np.sqrt((p*p).sum(axes) * (q*q).sum())
    assert (denom > 0).all()
    return f1, nll, (p*q).sum(axes) / denom, ((p-q)**2).sum(-1).mean(-1)


def score(path):
    d = pd.read_csv(path/"index.csv")
    test = d.loc[d["eval"]].reset_index(drop=True)
    with np.load(path/"predictions.npz", allow_pickle=False) as saved:
        z, q = saved["logits"], saved["reference"]
        arms, seeds, endpoints = saved["arms"], saved["seeds"], saved["endpoints"]
        picks = saved["epochs"]
    folds = range(d.fold.nunique())
    assert z.shape == (len(folds), len(seeds), len(arms), 2, len(test), d.y.nunique())
    with np.load(path/"per_arm.npz", allow_pickle=False) as extra:
        selected = pd.read_csv(path/"per_arm.csv", index_col="h")
        np.testing.assert_array_equal(extra["epochs"], selected[list(arms)].to_numpy())
        z = np.concatenate([z, extra["logits"][:, :, :, None]], axis=3)
        endpoints = [*endpoints, "per_arm"]
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-12)
    index = pd.MultiIndex.from_product([folds, seeds, arms, endpoints],
                                      names=["h", "seed", "arm", "endpoint"])
    parts = []
    for person, group in test.groupby("person"):
        ix = group.index
        values = metrics(z[..., ix, :].astype(float), q[ix], group.y.to_numpy())
        part = pd.DataFrame({key: data.ravel() for key, data in zip(METRICS, values)}, index=index)
        part["person"] = person
        part["role"] = np.where(index.get_level_values("h") == group.fold.iat[0], "unseen", "seen")
        parts.append(part)
    frame = pd.concat(parts).reset_index()
    assert np.isfinite(frame[METRICS]).all().all()
    frame.to_csv(path/"scores.csv.gz", index=False)
    return frame, picks


def component_path(scores, path, picks):
    """Check where E minus H first appears, on the same models at the common epoch."""
    fit = pd.read_csv(path/"fit.csv.gz")
    fit = fit.loc[fit.epoch == picks[fit.h]].pivot(index=["h","seed"], columns="arm", values="train_f1")
    main = scores.query("endpoint == 'selected' and role == 'unseen'")
    by_fold = main.groupby(["h","seed","arm"])[["f1","cos"]].mean().unstack()
    table = pd.DataFrame({"train_E-H": fit.E-fit.H, "unseen_E-H": by_fold.f1.E-by_fold.f1.H,
                          "cos_E-H": by_fold.cos.E-by_fold.cos.H})
    assert table.notna().all().all()
    table.to_csv(path/"composition.csv", float_format="%.8f")


def comparisons(scores, path):
    # Score each model first, then average within the same person and role.
    per = scores.groupby(["endpoint", "seed", "person", "role", "arm"])[METRICS].mean()
    roles = per.unstack("role")
    per.groupby(["endpoint", "role", "arm"]).mean().to_csv(path/"levels.csv")
    by_role = {role: roles.xs(role, level="role", axis=1) for role in ("unseen", "seen")}
    by_role["transfer"] = by_role["unseen"] - by_role["seen"]
    n = scores.person.nunique()
    # All contrasts use the same people in a draw, conditional on the fitted models.
    weights = np.random.default_rng(20261220).multinomial(n, np.ones(n)/n, 20000)/n
    rows = []
    for role, frame in by_role.items():
        for endpoint, part in frame.groupby(level="endpoint"):
            for a, b in CONTRASTS:
                diff = part.xs(a, level="arm") - part.xs(b, level="arm")
                people = diff.groupby("person").mean()
                seeds = diff.groupby("seed").f1.mean()
                assert len(people) == n and len(seeds) == 6 and len(diff) == 6*n
                lo, hi = np.quantile(weights @ people[["f1", "cos"]].to_numpy(), [.025, .975], axis=0)
                up = people.f1 > 1e-9
                down = people.f1 < -1e-9
                closer = people.cos > 1e-9
                rows.append(dict(endpoint=endpoint, role=role, contrast=f"{a}-{b}",
                                 **people.mean().to_dict(), f1_low=lo[0], f1_high=hi[0],
                                 up=up.sum(), tie=n-up.sum()-down.sum(), down=down.sum(),
                                 cos_low=lo[1], cos_high=hi[1], cos_up=closer.sum(),
                                 cos_up_f1_down=(closer & down).sum(), cos_up_f1_up=(closer & up).sum(),
                                 mse_lower=(people.mse < -1e-12).sum(),
                                 first=seeds.loc[9101:9103].mean(), fresh=seeds.loc[9201:9203].mean(),
                                 **{f"s{s}": value for s, value in seeds.items()}))
    effects = pd.DataFrame(rows)
    m = effects.set_index(["endpoint", "role", "contrast"])[METRICS].unstack("contrast")
    np.testing.assert_allclose(m.xs("H-D", axis=1, level=1)+m.xs("E-H", axis=1, level=1),
                               m.xs("E-D", axis=1, level=1), atol=1e-12)
    effects.to_csv(path/"effects.csv", index=False, float_format="%.8f")
    print(effects.query("endpoint=='selected' and contrast in ['E-D','H-D','E-H','E-SU']")[
        "role contrast f1 f1_low f1_high up tie down first fresh cos cos_up mse_lower".split()
    ].round(4).to_string(index=False))

def learning(path, picks):
    val = pd.read_csv(path/"inner.csv.gz")
    fit = pd.read_csv(path/"fit.csv.gz")
    curve = val.groupby(["h","epoch"]).val_nll.mean().unstack()
    np.testing.assert_array_equal(curve.idxmin(axis=1), picks)
    assert not (val.h == val.v).any()
    grid = [5, 10, 15, 20, 25, 30]
    assert sorted(val.epoch.unique()) == grid and sorted(fit.epoch.unique()) == grid
    train = val.groupby(["arm", "epoch"])[["train_f1","train_nll","val_f1","val_nll"]].mean()
    refit = fit.groupby(["arm", "epoch"])[["train_f1","train_nll"]].mean().add_prefix("outer_")
    curves = train.join(refit).reset_index()
    stop = val.loc[val.epoch == picks[val.h]]
    stop_fit = fit.loc[fit.epoch == picks[fit.h]]
    assert len(stop)*6 == len(val) and len(stop_fit)*6 == len(fit)
    chosen = stop.groupby("arm")[list(train.columns)].mean()
    chosen = chosen.join(stop_fit.groupby("arm")[["train_f1","train_nll"]].mean().add_prefix("outer_"))
    pd.concat([curves, chosen.assign(epoch="selected").reset_index()]).to_csv(
        path/"learning.csv", index=False, float_format="%.8f")
    # Same internal models before and after the last ten epochs.
    diff = val.set_index(["arm","h","v","seed","epoch"])[list(train.columns)].unstack("epoch")
    late = diff.xs(30, axis=1, level=1) - diff.xs(20, axis=1, level=1)
    late["nll_diverged"] = (late.train_nll < 0) & (late.val_nll > 0)
    late["f1_diverged"] = (late.train_f1 > 0) & (late.val_f1 < 0)
    late.groupby("arm").mean().to_csv(path/"late.csv", float_format="%.8f")
    print("selected", picks, "inner NLL train / validation, late change",
          late[["train_nll","val_nll"]].mean().round(5).to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["USC","MOT"])
    base = HERE / "results" / parser.parse_args().dataset
    check_targets(base)
    table, selected = score(base)
    learning(base, selected)
    component_path(table, base, selected)
    comparisons(table, base)
