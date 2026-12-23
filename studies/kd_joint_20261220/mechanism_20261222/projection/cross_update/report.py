"""Paired held-out evaluation and audit of the frozen cross-person update decisions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(P.parent))
from projection.selective.results import measure
from projection.analyze import ref, read_logits, SEEDS, TREE, DEEP, GROUPS, contrasts

PAIRS = ["Cross-" + a for a in ("LS10", "Select", "P2", "Dose", "Shuffle", "Free", "CE")] + [
    "Dose-LS10",
    "Shuffle-LS10",
    "Free-LS10",
]


def scores(panel):
    ds = {"strong": "MOT", "deep": "WISDM"}.get(panel, panel)
    if ds == "AICOS":
        df = pd.read_csv(P.parents[1] / "independent_20261222/results/evaluation.csv")
        z = read_logits(P.parent / "correction/AICOS.npz", ["CE"], df)
    else:
        df = ref.windows(ds)
        z = {"CE": ref.predictions(df, panel)["CE"]}
    z.update(read_logits(P / (ds + ".npz"), ["LS10"], df))
    z.update(read_logits(P / (panel + ".npz"), ["P2"], df))
    z.update(read_logits(P / "selective" / (panel + ".npz"), ["Select"], df))
    z.update(read_logits(HERE / (ds + ".npz"), ["Free"], df))
    z.update(read_logits(HERE / (panel + ".npz"), ["Cross", "Dose", "Shuffle"], df))
    return measure(panel, df, z)


def audit_updates(gates, people):
    keys = ["panel", "h", "seed", "person"]
    assert not gates.duplicated(keys).any()
    folds = people[people.arm == "LS10"][keys].rename(columns={"h": "v"})
    test = folds.merge(pd.DataFrame({"h": range(4)}), how="cross").query("v!=h")
    assert len(test) == len(gates)
    assert len(test.merge(gates, on=keys + ["v"], validate="1:1")) == len(test)
    for _, g in gates.groupby(["panel", "h", "seed", "v"]):
        assert set(g.person) == set(g.audit) and (g.person != g.audit).all()
        assert (g.judges == len(g) - 2).all()
    assert gates.mean_error.max() < 1e-7 and gates.optimizer_error.max() < 2e-6
    assert (gates.Dose_accept == gates.Cross_accept).all()
    frames = []
    for arm in ("Cross", "Dose", "Shuffle", "Free"):
        g = gates.dropna(subset=[arm + "_accept"]).copy()
        chosen = g[arm + "_accept"]
        if arm != "Dose":
            np.testing.assert_array_equal(chosen, (g[arm + "_soft"] > 0) & (g[arm + "_hard"] >= 0))
        stats = g[["panel", "h", "seed", "person"]].copy()
        stats["accept_pct"] = 100 * chosen
        for metric in ["soft", "hard", "audit_soft", "audit_hard"]:
            actual = g[arm + "_" + metric]
            stats["all_" + metric] = actual
            stats[metric] = chosen * actual
        stats["audit_soft_up"] = 100 * (stats.audit_soft > 0)
        stats["audit_hard_up"] = 100 * (stats.audit_hard > 0)
        stats["audit_hard_down"] = 100 * (stats.audit_hard < 0)
        stats["hard_tie_accept"] = 100 * chosen * (g[arm + "_hard"] == 0)
        per = stats.drop(columns=["h", "seed", "person"]).groupby("panel").mean()
        if arm == "Free":
            per.loc["strong"] = per.loc["MOT"]
            per.loc["deep"] = per.loc["WISDM"]
        for label in ("tree4", "deep2"):
            per.loc[label] = per.loc[list(GROUPS[label])].mean()
        frames.append(per.assign(arm=arm))
    return pd.concat(frames).reset_index()


def main():
    keys = ["panel", "h", "seed"]
    log = pd.read_csv(HERE / "training.csv").set_index(keys)
    expected = pd.MultiIndex.from_product([TREE + DEEP, range(4), SEEDS], names=keys)
    assert len(log) == 144 and len(expected.difference(log.index)) == 0 and log.replay.all()
    assert log.groupby("panel").eager.sum().eq(1).all()
    people = pd.concat([scores(p) for p in TREE + DEEP])
    check = people.query("arm=='Cross'").groupby(keys).accuracy.mean()
    np.testing.assert_allclose(log.held_end, check.loc[log.index], atol=1e-8, rtol=0)
    index = keys + ["person", "arm"]
    old = (
        pd.read_csv(P / "selective/people.csv.gz")
        .query("arm in ('LS10','P2','CE','Select')")
        .set_index(index)
    )
    np.testing.assert_allclose(people.set_index(index).loc[old.index, old.columns], old, atol=1e-7, rtol=0)
    gates = pd.read_csv(HERE / "updates.csv.gz")
    summary = audit_updates(gates, people)
    # Pair the same outer split and seed, without treating source trials as new test participants.
    f1 = people.groupby(keys + ["arm"]).F1.mean().unstack()
    cells = pd.DataFrame(index=f1.index)
    for arm in ("Cross", "Dose"):
        decision = gates[arm + "_accept"]
        for metric in ("audit_hard", "audit_soft"):
            cells[arm + "_" + metric] = (
                gates.assign(used=decision * gates[arm + "_" + metric]).groupby(keys).used.mean()
            )
        cells[arm + "_outer"] = f1[arm] - f1.LS10
    assert cells.notna().all().all()
    cols = ["F1", "accuracy", "NLL", "fixed", "harmed", "kept", "remaining", "prior_net", "other_net"]
    levels = people.groupby(["panel", "arm"])[cols].mean()
    for name in ("tree4", "deep2"):
        avg = levels.loc[list(GROUPS[name])].groupby(level="arm").mean()
        levels = pd.concat([levels, pd.concat({name: avg}, names=["panel"])])
    effect = pd.concat(
        [contrasts(people, "F1", PAIRS)]
        + [
            contrasts(people, m, ["Cross-LS10", "Cross-Select"])
            for m in ["accuracy", "fixed", "harmed", "prior_net", "other_net"]
        ]
    )
    people.to_csv(HERE / "people.csv.gz", float_format="%.12g", index=False)
    summary.to_csv(HERE / "audit.csv", index=False)
    cells.to_csv(HERE / "paired.csv")
    levels.to_csv(HERE / "levels.csv")
    effect.to_csv(HERE / "effects.csv", index=False)
    print(levels.F1.unstack().round(4).to_string())
    print(effect.query("metric=='F1' and panel in ['tree4','deep2']").round(4).to_string(index=False))
    print(summary.query("arm=='Cross'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
