"""Read-only model inputs. Recreate the three tables from stored logits on CPU."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M = HERE.parent
sys.path.insert(0, str(M))
from correction.analyze import ref, SEEDS, TREE, DEEP, weight_draw

GROUPS = {**{name: (name,) for name in TREE + DEEP}, "tree4": TREE, "deep2": DEEP}
ARMS = ("CE", "E", "P", "G", "I", "PI", "LS10", "C", "Fold", "P2")
PAIRS = ["P2-" + name for name in ARMS if name != "P2"] + [
    "PI-P",
    "PI-I",
    "P-G",
    "P-I",
    "P-E",
    "LS10-P",
    "LS10-CE",
    "C-LS10",
    "Fold-LS10",
]


def read_logits(path, names, df, seeds=SEEDS):
    out = {a: np.full((len(seeds), len(df), df.y.nunique()), np.nan) for a in names}
    with np.load(path) as f:
        for i, seed in enumerate(seeds):
            for h in range(4):
                for arm in names:
                    out[arm][i, df.fold == h] = f[f"fold{h}_{seed}_{arm}"]
    return out


def panel_scores(panel):
    ds = dict(strong="MOT", deep="WISDM").get(panel, panel)
    if ds == "AICOS":
        source = M.parent / "independent_20261222/results"
        df = pd.read_csv(source / "evaluation.csv")
        old = pd.read_csv(source / "scores.csv").query("pool=='test' and step==600")
        old = old.replace({"arm": {"PG": "P"}})
        z = read_logits(M / "correction/AICOS.npz", ["CE", "E", "P"], df)
    else:
        df = ref.windows(ds)
        old = pd.read_csv(M / "factorial/results/scores.csv.gz").query(
            "panel==@panel and regime=='original'"
        )
        z = ref.predictions(df, panel)
    z.update(read_logits(HERE / (panel + ".npz"), set(ARMS) - set(z) - {"LS10"}, df))
    z.update(read_logits(HERE / (ds + ".npz"), ["LS10"], df))
    assert all(np.isfinite(s).all() for s in z.values())
    people = df.groupby("person")
    folds = people.fold.first()
    assert people.fold.nunique().eq(1).all() and people.y.nunique().eq(df.y.nunique()).all()
    y = df.y.to_numpy()
    truth = np.eye(df.y.nunique())[y]
    base = z["CE"].argmax(2) == y
    frames = []
    for name in ARMS:
        value = z[name]
        pred = value.argmax(2)
        yes = np.eye(df.y.nunique())[pred]
        rows = []
        for ix in people.indices.values():
            a, b = truth[ix], yes[:, ix]
            rows.append((200 * (a * b).sum(1) / (a.sum(0) + b.sum(1))).mean(1))
        f1 = np.stack(rows)
        nll = np.logaddexp.reduce(value.astype(float), axis=2) - value[:, np.arange(len(y)), y]
        scores = dict(
            F1=f1,
            NLL=ref.group(df, nll),
            accuracy=100 * ref.group(df, pred == y),
            fixed=100 * ref.group(df, ~base & (pred == y)),
            harmed=100 * ref.group(df, base & (pred != y)),
        )
        np.testing.assert_allclose(
            scores["accuracy"] - 100 * ref.group(df, base), scores["fixed"] - scores["harmed"], atol=1e-9
        )
        if name in old.arm.values:
            anchor = old[old.arm == name]
            for key in ["F1", "NLL", "accuracy"]:
                test = anchor.pivot(index="person", columns="seed", values=key)[SEEDS]
                np.testing.assert_allclose(scores[key], test, rtol=0, atol=1e-6)
        frames.append(
            pd.DataFrame(
                dict(
                    panel=panel,
                    arm=name,
                    person=np.repeat(folds.index, 6),
                    h=np.repeat(folds.values, 6),
                    seed=np.tile(SEEDS, len(folds)),
                    **{k: v.ravel() for k, v in scores.items()},
                )
            )
        )
    return pd.concat(frames)


def contrasts(people, metric, pairs, groups=GROUPS, seed_ids=SEEDS):
    rng = np.random.default_rng(20261223)
    values = people.pivot(index=["panel", "h", "person", "seed"], columns="arm", values=metric)
    out = []
    for panel, names in groups.items():
        means, draws = [], []
        for name in names:
            f = values.loc[name]
            diffs = np.stack(
                [(f[x] - f[y]).unstack("seed")[list(seed_ids)].to_numpy() for x, y in (p.split("-") for p in pairs)]
            )
            users = weight_draw(rng, diffs.shape[1])
            seeds = weight_draw(rng, len(seed_ids))
            draws.append(np.stack([((users @ v) * seeds).sum(1) for v in diffs]))
            means.append(diffs.mean((1, 2)))
        pooled = np.mean(draws, axis=0)
        for i, (edge, delta) in enumerate(zip(pairs, np.mean(means, axis=0))):
            lo, hi = np.quantile(pooled[i], [0.025, 0.975])
            a, b = edge.split("-")
            frame = values.loc[list(names)]
            v = frame[a] - frame[b]
            u = v.groupby(level=["panel", "person"]).mean()

            def count(by, sign):
                return (sign * v.groupby(level=["panel", by]).mean() > 1e-9).sum()

            out.append(
                dict(
                    panel=panel,
                    metric=metric,
                    comparison=edge,
                    mean=delta,
                    lo=lo,
                    hi=hi,
                    up=(u > 1e-9).sum(),
                    down=(u < -1e-9).sum(),
                    people=len(u),
                    folds_up=count("h", 1),
                    seeds_up=count("seed", 1),
                    folds_down=count("h", -1),
                    seeds_down=count("seed", -1),
                    datasets_up=(np.array(means)[:, i] > 1e-9).sum(),
                )
            )
    return pd.DataFrame(out)


def main():
    audit = pd.read_csv(HERE / "training.csv")
    expected = pd.MultiIndex.from_product([TREE + DEEP, range(4), SEEDS])
    assert len(audit) == len(expected) and audit.replayed.all()
    assert not len(expected.difference(audit.set_index(["panel", "h", "seed"]).index))
    assert audit.groupby("panel").eager.sum().eq(1).all()
    assert audit[["mean_error", "pi_error"]].max().max() < 1e-7
    people = pd.concat([panel_scores(p) for p in TREE + DEEP])
    keys = ["panel", "h", "seed"]
    end = people[people.arm == "P2"].groupby(keys).accuracy.mean()
    np.testing.assert_allclose(end, audit.set_index(keys).held_end.loc[end.index], rtol=0, atol=1e-8)
    levels = people.groupby(["panel", "arm"])[["F1", "NLL", "accuracy", "fixed", "harmed"]].mean()
    for group, names in [("tree4", TREE), ("deep2", DEEP)]:
        overall = levels.loc[list(names)].groupby(level="arm").mean()
        levels = pd.concat([levels, pd.concat({group: overall}, names=["panel"])])
    # Secondary analysis of what changes when only the grouping changes.
    effects = pd.concat(
        [contrasts(people, "F1", PAIRS)]
        + [contrasts(people, metric, ["P2-Fold"]) for metric in ("fixed", "harmed", "accuracy")]
    )
    levels.to_csv(HERE / "levels.csv")
    effects.to_csv(HERE / "effects.csv", index=False)
    people.to_csv(HERE / "people.csv.gz", index=False, float_format="%.10g")
    print(levels.F1.unstack().round(3).to_string())
    print(effects.query("panel in ('tree4','deep2')").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
