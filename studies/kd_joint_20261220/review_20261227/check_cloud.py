"""Read only the user's saved predictions. No archive Python is imported or run."""
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

ZIP = Path.home() / "Downloads/HAR_P2_Math_20261227.zip"
ROOT = Path(__file__).resolve().parents[1]
FOLDS = list(combinations(range(4), 2))
SEEDS = (9101, 9102)
FIELDS = ["F", "acc", "N", "B"]
INDEX = ["dataset", "fold", "person", "seed"]
FAMILIES = {
    "KD": ["KD10", "KD25", "KD50"],
    "P2": ["P205", "P2", "P220"],
    "Pair": ["Pair10", "Pair25", "Pair50"],
    "Zero": ["Zero10", "Zero25", "Zero50"],
    "Cone": ["Cone"],
    "CE": ["CE"],
    "LS10": ["LS10"],
    "DKD25": ["DKD25"],
    "P2fixed": ["P2"],
    "KD25": ["KD25"],
}
EXTRA = {"ReP2", "Mean", "Norm", "Three"}


def file(archive, key):
    return BytesIO(archive.read(ZIP.stem + "/" + key))


def arrays(archive, key):
    return np.load(file(archive, key + ".npz"), allow_pickle=False)


def table(archive, key):
    return pd.read_csv(file(archive, "results/metrics/" + key + ".csv"))


def runs():
    for ds in ("UCI", "MOT"):
        for i, omit in enumerate(FOLDS):
            yield ds, "inner", 9103, i, omit
        for seed in SEEDS:
            for h in range(4):
                yield ds, "outer", seed, h, (h,)


def scores(z, y):
    pred = z.argmax(1)
    truth = np.eye(6)[y]
    counts = truth.sum(0) + np.bincount(pred, minlength=6)
    assert truth.sum(0).min() > 0
    f1 = 200 * ((pred == y) @ truth) / counts
    lp = log_softmax(z.astype(float), axis=1)
    return [
        f1.mean(),
        100 * (pred == y).mean(),
        -(lp * truth).sum(1).mean(),
        np.square(np.exp(lp) - truth).sum(1).mean(),
    ]


def recheck(archive):
    outer, inner = [], []
    arms = set(sum(FAMILIES.values(), []))
    for ds, stage, seed, i, held in runs():
        path = f"results/{stage}/{ds}_{seed}_{i}"
        with arrays(archive, path) as t:
            u, y, fold = t["person"], t["y"], t["fold"]
            assert set(fold) == set(held) and set(t["train_fold"]) == set(range(4)) - set(held)
            assert set(t["train_row"]).isdisjoint(t["row"])
        for arm in sorted(arms | EXTRA if stage == "outer" else arms):
            with arrays(archive, path + "_" + arm) as checkpoints:
                for step in (300, 450, 600):
                    z = checkpoints[f"s{step}"]
                    assert z.shape == (len(y), 6) and np.isfinite(z).all()
                    for person in np.unique(u):
                        ix = u == person
                        (v,) = np.unique(fold[ix])
                        # An inner fit predicts two folds. Only the fold OTHER than the test fold may score it.
                        h = v if stage == "outer" else next(iter(set(held) - {v}))
                        dst = outer if stage == "outer" else inner
                        dst.append([ds, h, person, seed, arm, step, *scores(z[ix], y[ix])])
    keys = INDEX + ["arm", "step"]
    out = pd.DataFrame(outer, columns=keys + FIELDS)
    val = pd.DataFrame(inner, columns=keys + FIELDS)
    assert len(out) == 41 * 2 * 20 * 3 and len(val) == 41 * 3 * 16 * 3
    assert not val.duplicated(keys).any() and not out.duplicated(keys).any()
    choices = []
    for (ds, h), group in val.groupby(["dataset", "fold"]):
        test = out[(out.dataset == ds) & (out.fold == h)]
        assert set(group.person).isdisjoint(test.person)
        for family, options in FAMILIES.items():
            mean = group[group.arm.isin(options)].groupby(["arm", "step"]).F.mean().reset_index()
            mean["level"] = mean.arm.map(options.index)
            assert len(mean) == len(options) * 3
            rank = mean.sort_values(["F", "step", "level"], ascending=[False, True, True])
            for mode, sub in [("selected", rank), ("at600", rank[rank.step == 600])]:
                best = sub.iloc[0]
                choices.append((ds, h, mode, family, best.arm, best.step, best.F))
    plan = pd.DataFrame(choices, columns="dataset fold mode family arm step F".split())
    saved = pd.concat([table(archive, ds + "_choices") for ds in ("UCI", "MOT")])
    joined = plan.merge(saved, on=list(plan.columns[:-1]), validate="1:1")
    assert len(joined) == len(plan) == len(saved) == 160 and abs(joined.F_x - joined.F_y).max() < 1e-8
    people = table(archive, "people")
    for row in people.drop_duplicates(["dataset", "fold", "mode", "method", "fit", "step"]).itertuples():
        if row.mode.startswith("fixed"):
            assert row.fit == row.method and row.step == int(row.mode[-3:])
            continue
        proxy = "Pair" if row.method == "ZeroMatch" else "Cone" if row.method in EXTRA else row.method
        lock = plan[
            (plan.dataset == row.dataset)
            & (plan.fold == row.fold)
            & (plan["mode"] == row.mode)
            & (plan.family == proxy)
        ].iloc[0]
        arm = lock.arm.replace("Pair", "Zero") if row.method == "ZeroMatch" else lock.arm
        assert row.step == lock.step and row.fit == (row.method if row.method in EXTRA else arm)
    idx = INDEX + ["mode", "method"]
    result = people.rename(columns={"fit": "arm"}).merge(out, on=keys, validate="m:1")
    assert len(result) == len(people) == 7380 and not result.duplicated(idx).any()
    calc = result.set_index(idx)[[k + "_y" for k in FIELDS]]
    calc.columns = FIELDS
    err = abs(calc.to_numpy() - result[[k + "_x" for k in FIELDS]].to_numpy()).max()
    pairs = table(archive, "paired")
    pairs[["left", "right"]] = pairs.contrast.str.split("-", expand=True)

    def pull(side):
        return calc.loc[pd.MultiIndex.from_frame(pairs[idx[:-1] + [side]])].to_numpy()

    gap = abs(pull("left") - pull("right") - pairs[FIELDS].to_numpy()).max()
    assert len(pairs) == 15088 and max(err, gap) < 1e-7
    print("Locks, people, pairs, max errors", len(plan), len(people), len(pairs), err, gap)
    return people


def summarize(people):
    comparisons = {
        "fixed600": [("Pair25", "Zero25"), ("Pair50", "Zero50"), ("Pair50", "KD25"), ("Cone", "ReP2")],
        "selected": [
            ("Pair", "ZeroMatch"),
            ("Pair", "Zero"),
            ("Pair", "KD"),
            ("Pair", "P2"),
            ("ZeroMatch", "KD"),
            ("ZeroMatch", "Zero"),
        ],
        "at600": [("Pair", "KD"), ("Pair", "ZeroMatch")],
    }
    rows = []
    for (ds, mode), group in people.groupby(["dataset", "mode"]):
        index = group.set_index(["fold", "person", "seed", "method"])[FIELDS]
        for left, right in comparisons.get(mode, []):
            d = index.xs(left, level="method") - index.xs(right, level="method")
            by = d.groupby("person").mean()
            n = len(by)
            draws = np.random.default_rng(261227).multinomial(n, np.ones(n) / n, size=20000) / n
            lo, hi = np.quantile(draws @ by.F.values, [0.025, 0.975])
            rows.append(
                [
                    ds,
                    mode,
                    left + "-" + right,
                    by.F.mean(),
                    lo,
                    hi,
                    (by.F > 1e-8).sum(),
                    (d.groupby("fold").F.mean() > 1e-8).sum(),
                    *d.groupby("seed").F.mean(),
                    by.N.mean(),
                    (by.N < -1e-8).sum(),
                ]
            )
    print(
        pd.DataFrame(rows, columns="ds mode diff F lo hi up folds seed1 seed2 N lower".split())
        .round(5)
        .to_string(index=False)
    )


def sensitivity(archive, people):
    rows = []
    for (ds, h), sub in people[people["mode"] == "selected"].groupby(["dataset", "fold"]):
        arms = ("Pair", "KD", "ZeroMatch", "Zero")
        temperatures = {}

        def read(path, method):
            ((arm, step),) = sub[sub.method == method][["fit", "step"]].drop_duplicates().values
            with arrays(archive, path + "_" + arm) as data:
                return data[f"s{step}"].astype(float)

        for method in arms:
            sets = []
            for i, omit in enumerate(FOLDS):
                if h not in omit:
                    continue
                path = f"results/inner/{ds}_9103_{i}"
                with arrays(archive, path) as meta:
                    ix = meta["fold"] != h
                    sets.append((meta["person"][ix], meta["y"][ix], read(path, method)[ix]))
            pu, py, logits = map(np.concatenate, zip(*sets))
            _, index, counts = np.unique(pu, return_inverse=True, return_counts=True)

            def loss(t):
                nll = -log_softmax(logits / t, axis=1)[np.arange(len(py)), py]
                return np.average(nll, weights=1 / counts[index])

            opt = minimize_scalar(loss, method="bounded", bounds=(0.25, 4.0), options={"xatol": 1e-8})
            assert opt.success and 0.251 < opt.x < 3.999
            temperatures[method] = opt.x
        for seed in SEEDS:
            path = f"results/outer/{ds}_{seed}_{h}"
            with arrays(archive, path) as meta:
                u, y = meta["person"], meta["y"]
                assert set(pu).isdisjoint(u) and set(meta["fold"]) == {h}
            left = read(path, "Pair")
            a = left.argmax(1)
            iy = np.arange(len(y)), y
            for method in arms[1:]:
                right = read(path, method)
                b = right.argmax(1)
                dn = log_softmax(right, axis=1)[iy] - log_softmax(left, axis=1)[iy]
                fix, harm = (a == y) & (b != y), (a != y) & (b == y)
                parts = np.stack(
                    [
                        100 * fix,
                        100 * harm,
                        dn,
                        dn * (a == b),
                        dn * ((a == y) & (b == y)),
                        dn * ((a != y) & (b != y)),
                    ]
                )
                for person in np.unique(u):
                    ix = u == person
                    x1 = scores(left[ix] / temperatures["Pair"], y[ix])
                    x2 = scores(right[ix] / temperatures[method], y[ix])
                    rows.append(
                        [
                            ds,
                            h,
                            person,
                            seed,
                            method,
                            *parts[:, ix].mean(1),
                            x1[2] - x2[2],
                            x1[3] - x2[3],
                        ]
                    )
    data = pd.DataFrame(
        rows, columns="ds h person seed ref fix harm N same correct wrong Ncal Bcal".split()
    )
    by = data.groupby(["ds", "ref", "person"])[list(data.columns[5:])].mean()
    print("Selected Pair minus reference\n", by.groupby(["ds", "ref"]).mean().round(6).to_string())
    print("People improved after scaling\n", by.Ncal.lt(-1e-9).groupby(["ds", "ref"]).sum())


if __name__ == "__main__":
    with ZipFile(ZIP) as archive:
        people = recheck(archive)
        summarize(people)
        sensitivity(archive, people)
