"""Post-hoc sensitivity of native-task CE, E and PG to checkpoint choice. No fits."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TREE = ROOT / "selection/results"
DEEP = ROOT / "stairs_control/results/selection"
STEPS = [150, 300, 450, 600]
KEY = ["h", "person", "seed"]
ARMS = ["CE", "E", "PG"]


def menus(ds):
    # Drop one validation fold from the average only. No refitting and no outer scoring.
    val = pd.read_csv(TREE / ds / "inner.csv.gz")
    old = pd.read_csv(TREE / ds / "choices.csv").set_index(["h", "policy"])
    base = ["CE"] + ["LS" + str(i) for i in (*range(1, 11), 12.5, 15, 17.5, 20, 25)]
    kd = ["CE", "LS10"] + [a+t for a in ("D", "H", "U", "C", "E", "PH", "PG") for t in ("1", "2")]
    for (policy, arms) in (("teacher", kd), ("baseline", base)):
        for h, g in val[val.arm.isin(arms)].groupby("h"):
            def winner(t):
                scores = t.groupby("arm")[["F1", "NLL"]].mean().loc[arms].assign(order=range(len(arms)))
                return scores.sort_values(["F1", "NLL", "order"], ascending=[False, True, True]).index[0]
            original = winner(g)
            assert original == old.at[(h, policy), "arm"]
            for v in sorted(g.v.unique()):
                yield ds, policy, h, v, original, winner(g[g.v != v])


def choose(ds, deep, fold):
    if deep:
        val = pd.read_csv(DEEP / "validation.csv.gz")
        names = {"E50": "E", "PG50": "PG"}
    else:
        val = pd.read_csv(ROOT / f"training_check/results/{ds}_paths.csv.gz").query("split=='valid'")
        names = {"E2": "E", "PG2": "PG"}
    val = val.replace({"arm": names})
    val = val[val.arm.isin(ARMS) & val.step.isin(STEPS)]
    assert (val.v == val.person.map(fold)).all() and (val.v != val.h).all()
    assert set(val.seed) == ({8101, 8102, 8103} if deep else {8101, 8102})
    keys = ["h", "arm", "step"]
    assert not val.duplicated(keys + ["person", "seed"]).any()
    assert len(val) == len(fold) * 3 * len(ARMS) * len(STEPS) * val.seed.nunique()
    curve = val.groupby(keys, as_index=False)[["F1", "NLL"]].mean()
    ranked = curve.sort_values(["F1", "NLL", "step"], ascending=[False, True, True])
    wins = ranked.drop_duplicates(["h", "arm"])[keys].sort_values(["h", "arm"])
    if deep:
        old = pd.read_csv(DEEP / "selected.csv").replace({"arm": names})
        assert len(wins.merge(old[keys])) == 12
    return wins


def paths(ds, deep, test):
    d = ROOT / "action_triangle/results/learning" / ds
    t = pd.concat([pd.read_csv(f) for f in d.glob("fold*.csv.gz")], ignore_index=True)
    if deep:
        t = t[t.arm.isin(["CE", "deep_E", "deep_PG"])].replace({"arm": {"deep_E": "E", "deep_PG": "PG"}})
    t = t[(t.split == "held") & t.arm.isin(ARMS)]
    keys = KEY + ["arm", "step", "original"]
    # For six-class tasks, 'stairs' is a redundant family row. Count down and up separately.
    native = t[t.action != "stairs"] if ds != "WISDM" else t
    assert not native.duplicated(keys + ["action"]).any()
    assert native.groupby(keys).size().eq(test.y.nunique()).all()
    f = native.groupby(keys).F1.mean()
    stair = t[t.action == "stairs"].set_index(keys)[["to_run", "recall"]]
    assert f.index.equals(stair.index.sort_values())
    scores = f.to_frame().join(stair).reset_index()
    assert scores.groupby("person").h.nunique().eq(1).all()
    assert set(scores.seed) == {9101, 9102, 9103, 9201, 9202, 9203}

    # Reconcile every original per-person, per-seed result against the stored logits.
    original = scores[scores.original].set_index(KEY + ["arm"]).sort_index()
    assert len(original) == test.person.nunique() * 6 * 3
    k = test.y.nunique()
    for (h, seed), part in original.groupby(level=["h", "seed"]):
        ev = test[test.fold == h].reset_index(drop=True)
        tag = f"fold{h}_{seed}"
        path = DEEP / f"outer/{tag}.npz" if deep else TREE / ds / tag / "scores.npz"
        with np.load(path) as file:
            for arm in ARMS:
                name = arm if arm == "CE" else arm + ("50" if deep else "2")
                pred = file[name + "_600" if deep else name].argmax(1)
                for u, g in ev.groupby("person"):
                    y, p = g.y.to_numpy(), pred[g.index]
                    cm = np.bincount(k * y + p, minlength=k*k).reshape(k, k)
                    macro = (200 * cm.diagonal() / (cm.sum(1) + cm.sum(0))).mean()
                    st = (y == 2) if k == 5 else (y < 2)
                    run = 100 * (p[st] == (1 if k == 5 else 3)).mean()
                    rec = 100 * ((p[st] == 2) if k == 5 else (p[st] < 2)).mean()
                    row = part.loc[(h, u, seed, arm), ["F1", "to_run", "recall"]]
                    np.testing.assert_allclose(row.to_numpy(float), [macro, run, rec], rtol=0, atol=1e-9)
    return scores


def comparison(t):
    table = t.pivot(index=KEY, columns="arm", values=["F1", "to_run", "recall"])
    assert table.notna().all().all()
    e, pg, ce = [table.xs(a, axis=1, level="arm") for a in ["E", "PG", "CE"]]
    delta = e - pg
    u = delta.groupby(["h", "person"]).mean()
    return dict(CE=ce.F1.mean(), E=e.F1.mean(), PG=pg.F1.mean(),
                E_CE=(e.F1-ce.F1).mean(), PG_CE=(pg.F1-ce.F1).mean(), E_PG=u.F1.mean(),
                n=len(u), lower=(u.F1 < -1e-9).sum(), folds_lower=(u.F1.groupby("h").mean() < 0).sum(),
                stair_recall=u.recall.mean(), stair_run=u.to_run.mean(),
                more=(u.to_run > 1e-9).sum(), fewer=(u.to_run < -1e-9).sum()), delta


def main():
    choices, summary, bounds = [], [], []
    ranks = [r for ds in ["KU", "MOT", "WISDM"] for r in menus(ds)]
    pd.DataFrame(ranks, columns="ds policy h omitted original winner".split()).to_csv(HERE / "menus.csv", index=False)
    for ds, deep in [("KU", False), ("MOT", False), ("WISDM", False), ("WISDM", True)]:
        label = ds + ("_deep" if deep else "_tree")
        ev = pd.read_csv(TREE / ds / "evaluation.csv.gz")
        fold = ev.groupby("person").fold.first()
        wins = choose(ds, deep, fold)
        choices.append(wins.assign(setting=label))
        scores = paths(ds, deep, ev)
        assert scores.person.map(fold).eq(scores.h).all()
        reads = {step: scores[scores.step == step] for step in STEPS}
        reads["original"] = scores[scores.original]
        reads["individual"] = scores.merge(wins, validate="many_to_one")
        reads["common_CE"] = scores.merge(wins[wins.arm == "CE"][["h", "step"]], validate="many_to_one")
        fixed = {}
        for rule, part in reads.items():
            assert len(part) == len(fold) * 6 * 3
            result, delta = comparison(part)
            if rule in STEPS:
                fixed[rule] = delta.groupby(["h", "person"]).mean().groupby("h").sum() / len(fold)
            if rule == "individual":
                rng = np.random.default_rng(22122026)
                matrix = delta.F1.unstack("seed").to_numpy()
                w, s = [rng.multinomial(n, np.full(n, 1/n), 25000) / n for n in matrix.shape]
                result["low"], result["high"] = np.percentile(((w @ matrix) * s).sum(1), [2.5, 97.5])
            summary.append(dict(setting=label, rule=rule, **result))
        # Outer-test stress bounds only. Never export a "best" schedule from these combinations.
        combo = np.array(list(product(range(4), repeat=4)))
        array = np.stack([fixed[t].loc[range(4), ["F1", "to_run", "recall"]] for t in STEPS])
        sums = array[combo, np.arange(4)].sum(1)
        for name, values in zip(["F1", "stair_run", "stair_recall"], sums.T):
            bounds.append(dict(setting=label, metric=name, minimum=values.min(), maximum=values.max(),
                               negative=(values < -1e-9).sum(), positive=(values > 1e-9).sum(), total=len(combo)))
    pd.concat(choices).to_csv(HERE / "steps.csv", index=False)
    pd.DataFrame(summary).to_csv(HERE / "contrasts.csv", index=False, float_format="%.7f")
    pd.DataFrame(bounds).to_csv(HERE / "bounds.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
