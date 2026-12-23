"""Paired held-person scores after freezing the inner training decisions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
K = P.parents[1]
sys.path[:0] = [str(P.parent), str(K)]
from projection.analyze import TREE, SEEDS, read_logits, contrasts
from projection.selective.results import measure
from independent_20261222.actions import LABELS

INDEX = ["panel", "h", "person", "seed"]
KEYS = ["panel", "h", "seed"]
GROUPS = {**{k: (k,) for k in TREE}, "tree4": TREE}
PAIRS = ["Rel-LS10", "Rel-P2", "Rel-Dose", "Rel-Rotate", "Dose-LS10", "Rotate-LS10", "P2-LS10"]
METRICS = ["F1", "accuracy", "NLL", "fixed", "harmed", "kept", "remaining"]
TARGETS = {
    "KU": {"walk_to_run": (2, [3]), "stand_to_sit": (4, [5])},
    "MOT": {"walk_to_down": (2, [0]), "walk_to_up": (2, [1]), "walk_to_stairs": (2, [0, 1])},
}


def panel(ds):
    path = (
        K / "independent_20261222/results/evaluation.csv"
        if ds == "AICOS"
        else K / "selection/results" / ds / "evaluation.csv.gz"
    )
    df = pd.read_csv(path)
    z = read_logits(P / f"{ds}.npz", ["LS10", "P2"], df)
    z.update(read_logits(HERE / f"{ds}.npz", ["Rel", "Dose", "Rotate"], df))
    metrics = measure(ds, df, z)
    pred = {a: v.argmax(2) for a, v in z.items()}
    names = LABELS[ds].split()
    k = len(names)
    actions, errors = [], []
    for u, ix in df.groupby("person").indices.items():
        y = df.y.values[ix]
        for j, s in enumerate(SEEDS):
            for arm, g in pred.items():
                q = g[j, ix]
                cm = np.bincount(k * y + q, minlength=k * k).reshape(k, k)
                hit = cm.diagonal()
                for name, (src, dst) in TARGETS.get(ds, {}).items():
                    errors.append(
                        (ds, df.fold.iloc[ix[0]], u, s, arm, name, 100 * cm[src, dst].sum() / cm[src].sum())
                    )
                for i, name in enumerate(names):
                    actions.append(
                        (
                            ds,
                            df.fold.iloc[ix[0]],
                            u,
                            s,
                            arm,
                            name,
                            200 * hit[i] / (cm[:, i].sum() + cm[i].sum()),
                            100 * hit[i] / cm[i].sum(),
                        )
                    )
    return (
        metrics[INDEX + ["arm"] + METRICS],
        pd.DataFrame(actions, columns=INDEX + ["arm", "action", "F1", "recall"]),
        errors,
    )


def main():
    log = pd.read_csv(HERE / "training.csv").set_index(KEYS)
    gates = pd.read_csv(HERE / "gates.csv")
    inner = pd.read_csv(HERE / "inner.csv.gz")
    anchors = (inner.P2 - inner.LS10).groupby([inner.panel, inner.h]).mean()
    checks = pd.read_csv(HERE / "inner_check.csv")
    assert len(log) == 96 and log.index.is_unique and log.replayed.all() and log.eager.sum() == 4
    assert log.mean_error.max() < 1e-7 and len(checks) == 48 and checks.eager.sum() == 4
    assert checks.mean_error.max() < 1e-7 and checks.alignment.max() < 2e-5
    obs, actions, errors = zip(*(panel(ds) for ds in TREE))
    data = pd.concat(obs, ignore_index=True)
    level = data.groupby(["panel", "arm"])[METRICS].mean()
    level = pd.concat([level, pd.concat({"tree4": level.groupby(level="arm").mean()}, names=["panel"])])
    wide = data.pivot(index=INDEX, columns="arm", values=METRICS)
    baseline = pd.read_csv(P / "people.csv.gz")
    ref = baseline[baseline.panel.isin(TREE) & baseline.arm.isin(["P2", "LS10"])].set_index(INDEX + ["arm"])
    np.testing.assert_allclose(
        data.set_index(INDEX + ["arm"]).loc[ref.index, "F1"], ref.F1, atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        wide.accuracy.sub(wide.accuracy.LS10, axis=0), wide.fixed - wide.harmed, atol=1e-8
    )
    end = wide.accuracy.Rel.groupby(level=KEYS).mean()
    np.testing.assert_allclose(log.held_end, end.loc[log.index], atol=1e-8, rtol=0)
    comparisons = pd.concat([contrasts(data, m, PAIRS, groups=GROUPS) for m in METRICS], ignore_index=True)
    diag = []
    for (ds, h), g in gates.groupby(["panel", "h"]):
        f = wide.F1.xs((ds, h), level=("panel", "h"))
        l = log.xs((ds, h), level=("panel", "h"))
        assert (l.active == g.keep.sum()).all()
        if not g.keep.any():
            assert (f.Rel == f.LS10).all()
        a = LABELS[ds].split()
        chosen = " ".join(a[x.y] + "-" + a[x.c] for x in g[g.keep].itertuples())
        diag.append(
            dict(
                panel=ds,
                h=h,
                n=len(g),
                kept=g.keep.sum(),
                signs_agree=(g.seed1 * g.seed2 > 0).sum(),
                retained=l.retained.mean(),
                inner_additive=g[g.keep].effect.sum(),
                inner_P2_LS10=anchors.loc[(ds, h)],
                outer_P2_LS10=(f.P2 - f.LS10).mean(),
                vs_LS10=(f.Rel - f.LS10).mean(),
                vs_P2=(f.Rel - f.P2).mean(),
                vs_Dose=(f.Rel - f.Dose).mean(),
                vs_Rotate=(f.Rel - f.Rotate).mean(),
                chosen=chosen,
            )
        )
    out = pd.DataFrame(diag)
    acts = pd.concat(actions)
    a = acts.groupby(["panel", "action", "arm"])[["F1", "recall"]].mean().unstack()
    a.columns = ["_".join(x) for x in a.columns]
    for arm in ["P2", "LS10", "Dose", "Rotate"]:
        a["vs_" + arm] = a.F1_Rel - a["F1_" + arm]
    np.testing.assert_allclose(
        a.groupby(level=0).F1_Rel.mean(), level.F1.unstack().drop("tree4").Rel, atol=1e-8
    )
    level.to_csv(HERE / "levels.csv")
    comparisons.to_csv(HERE / "effects.csv", index=False)
    out.to_csv(HERE / "decisions.csv", index=False)
    a.to_csv(HERE / "actions.csv")
    err = pd.DataFrame([row for block in errors for row in block], columns=INDEX + ["arm", "error", "rate"])
    rates = err.groupby(["panel", "error", "arm"]).rate.mean().unstack()
    mot = rates.loc["MOT"]
    np.testing.assert_allclose(mot.loc["walk_to_stairs"], mot.loc["walk_to_down"] + mot.loc["walk_to_up"])
    rates.to_csv(HERE / "errors.csv")
    data.to_csv(HERE / "people.csv.gz", float_format="%.12g", index=False)
    print(level.F1.unstack().round(4))
    print(comparisons.query("metric=='F1' and panel=='tree4'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
