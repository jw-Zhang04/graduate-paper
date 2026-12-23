"""Use saved logits. Average scores, never probabilities, over the three exchanges."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
K = P.parents[1]
sys.path[:0] = [str(P.parent), str(K)]
from projection.analyze import TREE, SEEDS, read_logits, contrasts, weight_draw
from projection.selective.results import measure
from independent_20261222.actions import LABELS, split_edges

INDEX = ["panel", "h", "person", "seed"]
KEYS = ["panel", "h", "seed"]
GROUPS = {**{a: (a,) for a in TREE}, "tree4": TREE}
METRICS = ["F1", "accuracy", "NLL", "fixed", "harmed", "walk_stairs", "stairs_walk"]
SWAP = ["swap1", "swap2", "swap3"]


def check(path):
    log = pd.read_csv(path / "training.csv").set_index(KEYS)
    index = pd.MultiIndex.from_product([TREE, range(4), SEEDS], names=KEYS)
    assert log.index.is_unique and len(log) == 96
    log = log.loc[index]
    assert log.replayed.all() and log.groupby(level=0).eager.sum().eq(1).all()
    assert log.mean_error.max() < 1e-7 and (log.filter(like="same_window") == 0).all().all()
    return log


def evaluate(ds, acc, actions, changes, edges):
    df = pd.read_csv(
        K / "independent_20261222/results/evaluation.csv"
        if ds == "AICOS"
        else K / "selection/results" / ds / "evaluation.csv.gz"
    )
    z = read_logits(P / f"{ds}.npz", ["P2", "LS10"], df)
    z.update({"six" + a[-1]: v for a, v in read_logits(HERE / f"{ds}.npz", SWAP, df).items()})
    arms = {"P2": ["six1", "six2", "six3"]}
    if acc:
        vals = read_logits(HERE / "sensors" / f"{ds}.npz", ["orig"] + SWAP, df)
        z["Acc"] = vals.pop("orig")
        z.update({"acc" + a[-1]: v for a, v in vals.items()})
        arms["Acc"] = ["acc1", "acc2", "acc3"]
    rows = measure(ds, df, z).set_index(INDEX + ["arm"])
    names = LABELS[ds].split()
    k = len(names)
    walk = names.index("walk")
    stairs = np.isin(names, ["up", "down", "stairs"])
    y = df.y.to_numpy()
    hard = {a: l.argmax(2) for a, l in z.items()}
    directions = []
    for person, ix in df.groupby("person").indices.items():
        h = df.fold.iloc[ix[0]]
        yt = y[ix]
        size = np.bincount(yt, minlength=k)
        assert min(size) > 0
        for s, seed in enumerate(SEEDS):
            tag = (ds, h, person, seed)
            pred = {a: lab[s, ix] for a, lab in hard.items()}
            for arm, b in pred.items():
                directions.append(
                    (
                        *tag,
                        arm,
                        100 * ((yt == walk) & stairs[b]).mean(),
                        100 * (stairs[yt] & (b == walk)).mean(),
                    )
                )
            for arm, draws in arms.items():
                a = pred[arm]
                comparators = [("swap", draws), ("LS10", ["LS10"])]
                if acc and arm == "P2":
                    comparators.append(("Acc", ["Acc"]))
                for comp, others in comparators:
                    for other in others:
                        b = pred[other]
                        ca, cb, pts, _ = split_edges(yt, a, b, k)
                        fixed = (a == yt) & (b != yt)
                        harmed = (a != yt) & (b == yt)
                        wrong = (a != b) & (a != yt) & (b != yt)
                        cf, df0 = ca.diagonal(), cb.diagonal()
                        # True-row contributions include false-positive costs on other labels.
                        f1 = 200 * (cf / (size + ca.sum(0)) - df0 / (size + cb.sum(0)))
                        # Symmetric decomposition of each reported class's F1 into
                        # changes of its true positives and false positives by source.
                        da, db = size + ca.sum(0), size + cb.sum(0)
                        rate = 100 * (ca - cb) / size[:, None]
                        credit = -100 * (ca - cb) * (cf + df0) / (da * db)
                        credit[np.diag_indices(k)] += 100 * (cf - df0) * (1 / da + 1 / db)
                        np.testing.assert_allclose(credit.sum(0), f1, atol=1e-9)
                        np.testing.assert_allclose(credit.sum(1) / k, pts.sum(1), atol=1e-9)
                        rec = 100 * (cf - df0) / size
                        fixes, damage = [
                            100 * np.bincount(yt, weights=m, minlength=k) / size for m in (fixed, harmed)
                        ]
                        np.testing.assert_allclose(fixes - damage, rec, atol=1e-9)
                        assert abs(pts.sum() - f1.mean()) < 1e-8
                        edge = arm + "-" + comp
                        for j, name in enumerate(names):
                            actions.append(
                                (*tag, edge, name, f1[j], rec[j], fixes[j], damage[j], pts[j].sum())
                            )
                            for col, guess in enumerate(names):
                                edges.append((ds, edge, name, guess, rate[j, col], credit[j, col]))
                        changes.append(
                            (*tag, edge, *(100 * m.mean() for m in (fixed, harmed, wrong)), pts.sum())
                        )
    cols = INDEX + ["arm", "walk_stairs", "stairs_walk"]
    d = pd.DataFrame(directions, columns=cols).set_index(INDEX + ["arm"])
    rows = rows.join(d, validate="one_to_one")[METRICS]
    assert rows.notna().all().all()
    result = [rows]
    for arm, draws in arms.items():
        s = rows.loc[rows.index.get_level_values("arm").isin(draws)].groupby(level=INDEX).mean()
        s["arm"] = "Swap6" if arm == "P2" else "Swap3"
        result.append(s.set_index("arm", append=True))
    return pd.concat(result).reset_index()


def aggregate(data, keys):
    frame = data.groupby(["panel"] + keys).mean(numeric_only=True)
    mean = frame.groupby(level=keys).mean()
    return pd.concat([frame, pd.concat({"tree4": mean}, names=["panel"])])


def sensitivity(scores, pairs):
    """Leave out one person per individual panel, or one dataset in the four-panel result."""
    values = scores.pivot(index=INDEX, columns="arm", values="F1")
    out = []
    for pair in pairs:
        a, b = pair.split("-")
        delta = values[a] - values[b]
        for ds in GROUPS:
            if ds == "tree4":
                matrix = delta.groupby(["panel", "seed"]).mean().unstack()
            else:
                matrix = delta.loc[ds].groupby(["person", "seed"]).mean().unstack()
            mu = matrix[SEEDS].mean(axis=1)
            left = (mu.sum() - mu) / (len(mu) - 1)
            out.append(
                [
                    ds,
                    pair,
                    mu.mean(),
                    left.min(),
                    left.max(),
                    matrix[SEEDS[:3]].to_numpy().mean(),
                    matrix[SEEDS[3:]].to_numpy().mean(),
                ]
            )
    return pd.DataFrame(
        out, columns=["panel", "comparison", "mean", "leave_min", "leave_max", "first3", "last3"]
    )


def sensor_effects(action, scores):
    """Paired, exploratory native-class contrasts. Keep every class in the output."""
    x = action.F1.unstack("pair")
    x["D6-D3"] = x["P2-swap"] - x["Acc-swap"]
    x["Swap6-Swap3"] = x["P2-Acc"] - x["D6-D3"]
    names = ["P2-Acc", "Swap6-Swap3", "D6-D3"]
    f = scores.pivot(index=INDEX, columns="arm", values="F1")
    for key in names:
        a, b = key.split("-")
        np.testing.assert_allclose(x[key].groupby(level=INDEX).mean(), f[a] - f[b], atol=1e-9)
    out = []
    rng = np.random.default_rng(20261223)
    for ds in TREE:
        raw = x.loc[ds]
        users = weight_draw(rng, raw.index.get_level_values("person").nunique())
        seeds = weight_draw(rng, len(SEEDS))
        for cls, table in raw.groupby(level="action"):
            for key in names:
                block = table[key].unstack("seed")[SEEDS].to_numpy()
                u = block.mean(1)
                loo = (u.sum() - u) / (len(u) - 1)
                lo, hi = np.quantile(((users @ block) * seeds).sum(1), [0.025, 0.975])
                out.append(
                    dict(
                        panel=ds,
                        action=cls,
                        comparison=key,
                        mean=u.mean(),
                        lo=lo,
                        hi=hi,
                        up=(u > 1e-9).sum(),
                        down=(u < -1e-9).sum(),
                        folds_up=(table[key].groupby(level="h").mean() > 1e-9).sum(),
                        seeds_up=(block.mean(0) > 1e-9).sum(),
                        leave_min=loo.min(),
                        leave_max=loo.max(),
                    )
                )
    return pd.DataFrame(out)


def main(acc):
    log = check(HERE)
    if acc:
        log3 = check(HERE / "sensors")
        assert log3.six_checked.sum() == 16
        for key in ["steps", "windows", "count", "weight_diff1", "weight_diff2", "weight_diff3"]:
            np.testing.assert_array_equal(log3[key], log[key])
    acts, events, edges = [], [], []
    scores = pd.concat([evaluate(ds, acc, acts, events, edges) for ds in TREE], ignore_index=True)
    old = pd.read_csv(P / "people.csv.gz")
    ref = old[old.panel.isin(TREE) & old.arm.isin(["P2", "LS10"])].set_index(INDEX + ["arm"])
    np.testing.assert_allclose(
        scores.set_index(INDEX + ["arm"]).loc[ref.index, METRICS[:3]], ref[METRICS[:3]], atol=1e-7, rtol=0
    )
    for fit, arm in [(log, "six1")] + ([(log3, "Acc")] if acc else []):
        end = scores[scores.arm == arm].groupby(KEYS).accuracy.mean()
        np.testing.assert_allclose(fit.held_end, end.loc[fit.index], atol=1e-8, rtol=0)
    wide = scores.pivot(index=INDEX, columns="arm", values=METRICS)
    pairs = ["P2-Swap6", "P2-LS10", "Swap6-LS10"]
    draws = ["P2-six1", "P2-six2", "P2-six3"]
    if acc:
        pairs += ["Acc-Swap3", "Acc-LS10", "Swap3-LS10", "P2-Acc", "Swap6-Swap3", "D6-D3"]
        draws += ["Acc-acc1", "Acc-acc2", "Acc-acc3"]
        for tag, a, b in [("D6", "P2", "Swap6"), ("D3", "Acc", "Swap3")]:
            part = wide.xs(a, level=1, axis=1) - wide.xs(b, level=1, axis=1)
            scores = pd.concat([scores, part.reset_index().assign(arm=tag)], ignore_index=True)
    effects = pd.concat(
        [contrasts(scores, m, pairs + draws if m == "F1" else pairs, groups=GROUPS) for m in METRICS],
        ignore_index=True,
    )
    robust = sensitivity(scores, pairs)
    cols = ["panel", "comparison"]
    reference = effects[effects.metric == "F1"].set_index(cols)
    np.testing.assert_allclose(robust["mean"], reference.loc[robust.set_index(cols).index, "mean"], atol=1e-9)
    if not acc:
        print(robust.round(4).to_string(index=False))
        return
    people = scores[~scores.arm.isin(["D6", "D3"])]
    levels = aggregate(people[["panel", "arm"] + METRICS], ["arm"])
    ev = pd.DataFrame(events, columns=INDEX + ["pair", "fixed", "harmed", "other", "F1"])
    ev = ev.groupby(INDEX + ["pair"]).mean()
    action = pd.DataFrame(
        acts, columns=INDEX + ["pair", "action", "F1", "recall", "fixed", "harmed", "points"]
    )
    action = action.groupby(INDEX + ["pair", "action"]).mean()
    np.testing.assert_allclose(action.points.groupby(level=INDEX + ["pair"]).sum(), ev.F1, atol=1e-9)
    for a in ["P2", "Acc"] if acc else ["P2"]:
        for b in ["LS10", "swap", "Acc"] if acc and a == "P2" else ["LS10", "swap"]:
            cur = ev.xs(a + "-" + b, level="pair")
            tgt = ("Swap6" if a == "P2" else "Swap3") if b == "swap" else b
            np.testing.assert_allclose(cur.F1, wide.F1[a] - wide.F1[tgt], atol=1e-9)
            np.testing.assert_allclose(
                cur.fixed - cur.harmed, wide.accuracy[a] - wide.accuracy[tgt], atol=1e-9
            )
    detail = action.groupby(level=["panel", "pair", "action"]).mean()
    counts = action.F1.groupby(level=["panel", "pair", "action", "person"]).mean()
    detail["people_up"] = (counts > 1e-9).groupby(level=[0, 1, 2]).sum()
    detail["people_down"] = (counts < -1e-9).groupby(level=[0, 1, 2]).sum()
    edge = pd.DataFrame(edges, columns=["panel", "pair", "true", "predicted", "rate", "class_f1_points"])
    edge = edge.groupby(["panel", "pair", "true", "predicted"]).mean()
    np.testing.assert_allclose(edge.class_f1_points.groupby(level=[0, 1, 3]).sum(), detail.F1, atol=1e-9)
    outcomes = aggregate(ev.reset_index()[["panel", "pair", "fixed", "harmed", "other", "F1"]], ["pair"])
    sensor_effects(action, scores).to_csv(HERE / "sensors/by_action.csv", index=False)
    levels.to_csv(HERE / "levels.csv")
    effects.to_csv(HERE / "effects.csv", index=False)
    robust.to_csv(HERE / "sensitivity.csv", index=False)
    people.to_csv(HERE / "people.csv.gz", index=False, float_format="%.12g")
    outcomes.to_csv(HERE / "changes.csv")
    detail.to_csv(HERE / "actions.csv")
    edge.to_csv(HERE / "edges.csv")
    print(levels.F1.unstack().round(4).to_string())
    print(effects[(effects.metric == "F1") & effects.comparison.isin(pairs)].round(4).to_string(index=False))


if __name__ == "__main__":
    main("--six-only" not in sys.argv)
