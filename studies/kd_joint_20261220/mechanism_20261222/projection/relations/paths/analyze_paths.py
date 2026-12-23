"""Action-level and path-level comparisons. Only saved logits and held-window manifests."""
from pathlib import Path
from contextlib import ExitStack
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
R = HERE.parent
P = R.parent
K = P.parents[1]
sys.path[:0] = [str(P.parent), str(K)]
from projection.analyze import SEEDS, weight_draw
from independent_20261222.actions import LABELS

DATASETS = ("KU", "MOT", "WISDM", "AICOS")
# First letter of each ordered switch: old training target. Second: replacement.
SWITCHES = ("RP", "BU", "BR", "UP", "BP")
INDEX = ["panel", "h", "person", "seed"]
TERMS = ["total", "head", "trajectory", "probe", "head_old", "head_new", "trajectory_old", "trajectory_new"]


def manifest(ds):
    path = (
        K / "independent_20261222/results/evaluation.csv"
        if ds == "AICOS"
        else K / "selection/results" / ds / "evaluation.csv.gz"
    )
    return pd.read_csv(path)


def scores(z, y, names):
    k = len(names)
    z = z.astype(float)
    p = z.argmax(1)
    loc = names.index
    run, stand, sit = map(loc, ("run", "stand", "sit"))
    static = np.isin(y, [stand, sit])
    d = k - 2
    assert {stand, sit} == {d, d + 1}

    def f1(target, guess, n):
        m = np.bincount(n * target + guess, minlength=n * n).reshape(n, n)
        assert np.all(m.sum(1) > 0)
        return 200 * m.diagonal() / (m.sum(1) + m.sum(0))

    full = f1(y, p, k)
    dyn = f1(y[~static], z[~static, :d].argmax(1), d)
    ss = f1(y[static] - d, z[static, d:].argmax(1), 2)
    truth = z[np.arange(len(y)), y]
    denom = logsumexp(z, axis=1)
    group = np.where(static, logsumexp(z[:, d:], axis=1), logsumexp(z[:, :d], axis=1))
    inside = group - truth
    between = (denom - group).mean()
    ds = inside[~static].sum() / len(y)
    st = inside[static].sum() / len(y)
    nll = (denom - truth).mean()
    assert abs(between + ds + st - nll) < 1e-10
    stairs = [loc("stairs")] if "stairs" in names else [loc("up"), loc("down")]

    # Post-hoc, threshold-free ordering within one held person and seed.
    def auc(pos, neg, gap):
        n, m = pos.sum(), neg.sum()
        ranks = rankdata(np.r_[gap[pos], gap[neg]])
        return 100 * (ranks[:n].sum() - n * (n + 1) / 2) / (n * m)

    seat = auc(y == stand, y == sit, z[:, stand] - z[:, sit])
    gait = auc(y == loc("walk"), np.isin(y, stairs), z[:, loc("walk")] - z[:, stairs].max(1))
    return dict(
        macro=full.mean(),
        accuracy=100 * (p == y).mean(),
        run=full[run],
        stand=full[stand],
        seat_auc=seat,
        gait_auc=gait,
        sit=full[sit],
        walk=full[loc("walk")],
        run_recall=100 * (p[y == run] == run).mean(),
        false_run=100 * (p[y != run] == run).mean(),
        stand_to_sit=100 * (p[y == stand] == sit).mean(),
        sit_to_stand=100 * (p[y == sit] == stand).mean(),
        stand_recall=100 * (p[y == stand] == stand).mean(),
        walk_stairs=100 * np.isin(p[y == loc("walk")], stairs).mean(),
        dynamic_F1=dyn.mean(),
        static_F1=ss.mean(),
        NLL=nll,
        between=between,
        dynamic=ds,
        static=st,
    )


def observe(ds):
    df = manifest(ds)
    names = LABELS[ds].split()
    rows = []
    with ExitStack() as stack:

        def read(path):
            return stack.enter_context(np.load(path, allow_pickle=False))

        base = read(P / f"{ds}.npz")
        new = read(HERE / f"{ds}.npz")
        ls = read(HERE / f"{ds}_ls.npz")
        if ds == "KU":
            old = read(P / "pairing/sensors/KU.npz")
            aux = read(R / "sources/KU.npz")
        assert len(new.files) == 24 * (28 if ds == "KU" else 13)
        for h, sub in df.groupby("fold"):
            y = sub.y.to_numpy()
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                z = {a[len(stem) :]: new[a] for a in new.files if a.startswith(stem)}
                z["P_P"] = base[stem + "P2"]
                z["L_L"] = base[stem + "LS10"]
                z["L_probe"] = ls[stem + "L_probe"]
                if ds == "KU":
                    z.update(B_B=old[stem + "orig"], R_R=aux[stem + "orig_6"], U_U=aux[stem + "orig_1"])
                for name, v in z.items():
                    assert v.shape == (len(y), len(names)) and np.isfinite(v).all()
                    for u, ix in sub.groupby("person").indices.items():
                        rows.append(
                            dict(panel=ds, h=h, person=u, seed=seed, arm=name, **scores(v[ix], y[ix], names))
                        )
    log = pd.read_csv(HERE / "training.csv").query("panel == @ds").reset_index(drop=True)
    tab = pd.DataFrame(rows)
    assert not tab.duplicated(INDEX + ["arm"]).any()
    native = tab.groupby(["h", "seed", "arm"]).accuracy.mean()
    assert log.eager.sum() == 1 and log.mean_error.max() < 1e-7 and log.probe_grad.max() < 1e-7
    assert len(log) == 24 * (7 if ds == "KU" else 4)
    control = pd.read_csv(HERE / "ls.csv").query("panel == @ds").reset_index(drop=True)
    assert len(control) == 24 and control.probe_grad.max() < 1e-7
    log = pd.concat([log, control])
    assert not log.duplicated(["h", "seed", "arm"]).any()
    for row in log.itertuples():
        np.testing.assert_allclose(
            row.held_end, native[row.h, row.seed, row.arm + "_" + row.arm], rtol=0, atol=1e-9
        )
    return tab


def split(tab):
    f = {a: g.drop(columns="arm").set_index(INDEX).sort_index() for a, g in tab.groupby("arm")}

    def switch(b, a):
        bb, ba, ab, aa = [f[i + "_" + j] for i, j in [(b, b), (b, a), (a, b), (a, a)]]
        h0, h1 = ba - bb, aa - ab
        t0, t1 = ab - bb, aa - ba
        total = aa - bb
        diffs = [total, (h0 + h1) / 2, (t0 + t1) / 2, f[a + "_probe"] - f[b + "_probe"], h0, h1, t0, t1]
        np.testing.assert_allclose(total, diffs[1] + diffs[2], atol=1e-10)
        return pd.concat(dict(zip(TERMS, diffs)), names=["term"])

    draws = [switch(f"X{j}", "P") for j in (1, 2, 3)]
    blocks = {"static": sum(draws) / 3}
    native = f["P_P"] - f["L_L"]
    probe = f["P_probe"] - f["L_probe"]
    p_gain = f["P_probe"] - f["P_P"]
    l_gain = f["L_probe"] - f["L_L"]
    np.testing.assert_allclose(p_gain - l_gain, probe - native, atol=1e-10)
    blocks["readout"] = pd.concat(
        dict(native=native, probe=probe, p_gain=p_gain, l_gain=l_gain, interaction=probe - native),
        names=["term"],
    )
    if "R_R" in f:
        blocks.update({key: switch(*key) for key in SWITCHES})
        for tag in ("total", "probe"):
            for m, n in [("BU", "UP"), ("BR", "RP")]:
                np.testing.assert_allclose(
                    blocks[m].loc[tag] + blocks[n].loc[tag], blocks["BP"].loc[tag], atol=1e-10
                )
    ref = pd.read_csv(R / "sources/effects.csv").set_index(["panel", "source", "outcome"])
    if "R_R" in f:
        for key, col in [("RP", "last"), ("BU", "first"), ("BP", "mean")]:
            for metric in ("stand", "run", "stand_to_sit", "macro"):
                np.testing.assert_allclose(
                    blocks[key].loc["total", metric].mean(),
                    ref.loc[("KU", "total" if key == "BP" else "run", metric), col],
                    atol=1e-9,
                )
    if tab.panel.iloc[0] == "MOT":
        for metric, outcome in [("macro", "macro"), ("walk_stairs", "walk_to_stairs")]:
            np.testing.assert_allclose(
                blocks["static"].loc["total", metric].mean(),
                ref.loc[("MOT", "rest_static", outcome), "last"],
                atol=1e-9,
            )
    return pd.concat(blocks, names=["switch"])


def summarize(effects):
    rng = np.random.default_rng(20261224)
    panels = effects.index.unique("panel")
    weights = {}
    for ds in panels:
        group = effects.xs(ds, level="panel")
        weights[ds] = weight_draw(rng, len(group.index.unique("person"))), weight_draw(rng, len(SEEDS))
    rows = []
    for (key, term), frame in effects.groupby(["switch", "term"]):
        for metric in frame:
            parts = {}
            for ds, v in frame[metric].groupby("panel"):
                z = v.unstack("seed")[SEEDS]
                u, s = weights[ds]
                users = z.mean(axis=1).to_numpy()
                folds = z.groupby("h").mean().mean(axis=1).to_numpy()
                seeds = z.mean().to_numpy()
                draws = ((u @ z.to_numpy()) * s).sum(axis=1)
                leave = (users.sum() - users) / (len(users) - 1)
                parts[ds] = (users.mean(), draws, users, folds, seeds, leave)
            if len(parts) == len(DATASETS):
                means, boot, people, folds, seeds, leave = zip(*parts.values())
                avg = np.mean(means)
                loo = np.concatenate([avg + (l - m) / len(parts) for l, m in zip(leave, means)])
                parts["tree4"] = (
                    avg,
                    np.mean(boot, axis=0),
                    np.concatenate(people),
                    np.concatenate(folds),
                    np.concatenate(seeds),
                    loo,
                )
            for ds, (avg, draws, people, folds, seeds, leave) in parts.items():
                lo, hi = np.quantile(draws, [0.025, 0.975])
                row = dict(
                    panel=ds,
                    switch=key,
                    term=term,
                    metric=metric,
                    mean=avg,
                    lo=lo,
                    hi=hi,
                    leave_min=leave.min(),
                    leave_max=leave.max(),
                )
                for name, values in [("people", people), ("folds", folds), ("seeds", seeds)]:
                    row[name + "_up"] = (values > 1e-10).sum()
                    row[name + "_down"] = (values < -1e-10).sum()
                rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    panels = sys.argv[1:] or DATASETS
    data = [observe(ds) for ds in panels]
    effects = pd.concat([split(tab) for tab in data])
    table = summarize(effects)
    if tuple(panels) == DATASETS:
        table.to_csv(HERE / "effects.csv", index=False)
        pd.concat(data).to_csv(HERE / "people.csv.gz", index=False)
    focus = table[
        table.term.isin(TERMS[:4])
        & table.metric.isin(["macro", "run", "stand", "walk_stairs", "dynamic_F1", "static", "dynamic"])
        & (table.switch != "readout")
    ]
    print(focus.pivot(index=["panel", "switch", "metric"], columns="term", values="mean").round(6))
    readout = table.query("switch == 'readout' and metric == 'macro'")
    print(readout.pivot(index="panel", columns="term", values="mean").round(6))
