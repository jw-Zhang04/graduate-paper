"""Separate confidence, rival structure and correct candidate names with paired logits."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import read, save, INDEX, contrasts
from projection.analyze import weight_draw

PAIRS = ["Rival-LS10", "P2-C", "C-LS10", "P2-Rival", "P2-LS10",
         "Rival-RotR", "P2-RotP", "RotR-LS10", "RotP-C"]


def teacher_change(names):
    """Post hoc, same participants, folds, seeds and candidate maps for both teachers."""
    rng = np.random.default_rng(20261223)
    names = names.assign(interaction=names.variable - names.constant)
    tree, deep, draws, persons = [], [], [], []
    for a, b in [("MOT", "strong"), ("WISDM", "deep")]:
        x, y = names.loc[a], names.loc[b]
        pd.testing.assert_index_equal(x.index, y.index)
        z = (y - x).unstack("seed")
        people, seeds = weight_draw(rng, len(z)), weight_draw(rng, 6)
        draws.append(np.stack([((people @ z[col].values) * seeds).sum(1) for col in names]))
        persons.append((y - x).groupby("person").mean())
        tree.append(x.mean())
        deep.append(y.mean())
    lo, hi = np.quantile(np.mean(draws, axis=0), [.025, .975], axis=1)
    table = pd.DataFrame({"tree": pd.concat(tree, axis=1).mean(axis=1),
                          "deep": pd.concat(deep, axis=1).mean(axis=1)})
    users = pd.concat(persons, ignore_index=True)
    table.assign(change=table.deep-table.tree, lo=lo, hi=hi, up=(users > 1e-9).sum(),
                 down=(users < -1e-9).sum(), people=len(users)).to_csv(HERE / "matched.csv", index_label="effect")


if __name__ == "__main__":
    log, data = read(HERE, ["Rival", "RotR", "RotP"])
    assert log[["RotR_tv", "RotP_tv"]].min().min() > 0
    wide = data.pivot(index=INDEX, columns="arm", values="F1")
    delta = pd.DataFrame({"variable": wide.P2 - wide.C, "constant": wide.Rival - wide.LS10})
    np.testing.assert_allclose(delta.variable - delta.constant,
                               (wide.P2 - wide.Rival) - (wide.C - wide.LS10))
    interaction = contrasts(delta.reset_index().melt(INDEX, var_name="arm", value_name="F1"),
                            "F1", ["variable-constant"])
    interaction["comparison"] = "(P2-C)-(Rival-LS10)"
    # Exploratory: added after seeing the four tree means. The two maps are identical per group.
    names = pd.DataFrame({"variable": wide.P2 - wide.RotP, "constant": wide.Rival - wide.RotR})
    teacher_change(names)
    mapping = contrasts(names.reset_index().melt(INDEX, var_name="arm", value_name="F1"),
                        "F1", ["variable-constant"])
    mapping["comparison"] = "(P2-RotP)-(Rival-RotR)"
    effects = pd.concat([contrasts(data, "F1", PAIRS), interaction, mapping] + [
        contrasts(data, metric, ["Rival-LS10", "Rival-RotR", "P2-RotP"])
        for metric in ("accuracy", "fixed", "harmed", "NLL")])
    save(HERE, data, effects)
