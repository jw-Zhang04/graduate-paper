"""Recompute equal-person metrics and the fixed decomposition, without fitting any network."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(P.parent))
from projection.selective.results import measure
from projection.analyze import ref, read_logits, SEEDS, TREE, DEEP, contrasts

KEYS = ["panel", "h", "seed"]
INDEX = KEYS + ["person"]
PAIRS = ["P2-J", "P2-LS10", "J-LS10", "J-CE", "C-JC", "P2-C", "J-JC", "JC-LS10"]


def scores(panel, dest, names):
    ds = {"strong": "MOT", "deep": "WISDM"}.get(panel, panel)
    if ds == "AICOS":
        df = pd.read_csv(P.parents[1] / "independent_20261222/results/evaluation.csv")
        z = read_logits(P.parent / "correction/AICOS.npz", ["CE"], df)
    else:
        df = ref.windows(ds)
        z = {"CE": ref.predictions(df, panel)["CE"]}
    z.update(read_logits(P / (ds + ".npz"), ["LS10"], df))
    z.update(read_logits(P / (panel + ".npz"), ["P2", "C"], df))
    z.update(read_logits(dest / (panel + ".npz"), names, df))
    return measure(panel, df, z)[INDEX + ["arm", "F1", "accuracy", "NLL", "fixed", "harmed"]]


def aggregate(tab):
    pieces = [tab]
    for group, names in [("tree4", TREE), ("deep2", DEEP)]:
        grouped = tab.loc[list(names)].groupby(level="arm").mean()
        pieces.append(pd.concat({group: grouped}, names=["panel"]))
    return pd.concat(pieces)


def read(dest, names):
    log = pd.read_csv(dest / "training.csv").set_index(KEYS)
    index = pd.MultiIndex.from_product([TREE + DEEP, range(4), SEEDS], names=KEYS)
    assert log.index.is_unique and len(log) == len(index)
    log = log.loc[index]
    assert log.replayed.all() and log.groupby(level=0).eager.sum().eq(1).all()
    assert log.mean_error.max() < 1e-7
    data = pd.concat([scores(a, dest, names) for a in TREE + DEEP], ignore_index=True)
    old = pd.read_csv(P / "people.csv.gz").query("arm in ('CE','LS10','P2','C')").set_index(INDEX+["arm"])
    cols = ["F1", "accuracy", "NLL"]
    np.testing.assert_allclose(data.set_index(INDEX+["arm"]).loc[old.index, cols], old[cols], atol=1e-7, rtol=0)
    end = data[data.arm == names[0]].groupby(KEYS).accuracy.mean()
    np.testing.assert_allclose(log.held_end, end.loc[log.index], atol=1e-8, rtol=0)
    return log, data


def save(dest, data, effects):
    levels = aggregate(data.groupby(["panel", "arm"])[["F1", "accuracy", "NLL", "fixed", "harmed"]].mean())
    levels.to_csv(dest / "levels.csv")
    effects.to_csv(dest / "effects.csv", index=False)
    data.to_csv(dest / "people.csv.gz", index=False, float_format="%.12g")
    print(levels.F1.unstack().round(4).to_string())
    print(effects[effects.panel.isin(["tree4","deep2"])].round(4).to_string(index=False))


def main():
    log, data = read(HERE, ["J", "JC"])
    assert log.identity_error.max() < 1e-8
    wide = data.pivot(index=INDEX, columns="arm", values="F1")
    delta = pd.DataFrame({"R2": wide.P2 - wide.C, "RJ": wide.J - wide.JC})
    np.testing.assert_allclose(wide.P2 - wide.J, (wide.C - wide.JC) + delta.R2 - delta.RJ)
    interaction = contrasts(delta.reset_index().melt(INDEX, var_name="arm", value_name="F1"), "F1", ["R2-RJ"])
    interaction["comparison"] = "(P2-C)-(J-JC)"
    effects = pd.concat([contrasts(data, "F1", PAIRS), interaction] + [
        contrasts(data, metric, ["P2-J"]) for metric in ("accuracy", "NLL", "fixed", "harmed")])
    save(HERE, data, effects)
    geom = log.groupby(level=0)[["kl_p2","kl_j","extra_kl","binary_extra","true_mae","true_gt1"]].mean()
    geom["cost_pct"] = 100 * geom.extra_kl / geom.kl_p2
    print(geom.round(6).to_string())


if __name__ == "__main__":
    main()
