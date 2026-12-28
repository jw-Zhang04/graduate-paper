"""Paired per-person scoring from locked GPU logits. Training and selection never import this file."""
import numpy as np
import pandas as pd

from choose import HERE, LABELS, POOLS, manifest, choose
from score import metrics, weights, SEEDS

RESULT = HERE / "results"
ID = ["ds", "h", "seed", "person"]
MEASURES = "F1 acc NLL top2 walk run sit stand stairs stairs_native walk_stairs stairs_walk".split()
FAMILIES = ["P2", "Signal", "Residual", "Shared", "Cone", "Pair"]
BASES = ["CE", "KD", "Low", "Temp1", "DKD", "DIST", "BT", "Mass"]


def comparisons(mode):
    if mode == "fixed600":
        return [("Pair50", r) for r in ("Zero50", "KD25", "P2", "Shared")] + [("Shared", "P2")]
    pairs = [(a, b) for a in FAMILIES for b in BASES]
    pairs += [(a, b) for a in FAMILIES for b in FAMILIES if a != b]
    pairs += [
        ("Shared", "P2Match"),
        ("Pair", "ZeroMatch"),
        ("Pair", "Zero"),
        ("Cone", "ReP2"),
        ("Mass", "Raw50"),
        ("ZeroMatch", "KD"),
        ("ZeroMatch", "Zero"),
    ]
    pairs += [(l, r) for l in BASES for r in ("CE", "KD", "Low", "Temp1", "Mass") if l != r]
    if mode == "tuned":
        pairs += [("Math64", a) for a in ("Base64", "Low64", "Mass", "KD", "Low")]
        pairs += [(a, b) for a in FAMILIES for b in ("Base64", "Low64")]
    return list(dict.fromkeys(pairs))


def load_plan(ds):
    plan = pd.read_csv(HERE / "locks" / f"{ds}_locked.csv")
    picked = pd.read_csv(HERE / "locks/pools.csv").query("ds == @ds").reset_index(drop=True)
    pd.testing.assert_frame_equal(picked, choose(ds))
    for m in picked.itertuples():
        own = plan[(plan.h == m.h) & (plan["mode"] == "tuned") & (plan.arm == m.arm)]
        assert len(own) == 1 and own.config.iat[0] == m.config and own.steps.iat[0] == m.steps
    pool = picked.assign(mode="tuned", arm=picked.pool)
    joined = pd.concat([plan, pool[plan.columns.intersection(pool.columns)]], ignore_index=True)
    assert not joined.duplicated(["mode", "h", "arm"]).any()
    return joined


def records(ds):
    roster, plan = manifest(ds), load_plan(ds)
    names = LABELS[ds].split()
    for h, held in roster.groupby("h"):
        key = f"{ds}_{h}"
        with np.load(HERE / "outer" / (key + ".npz"), allow_pickle=False) as saved:
            parts = plan[plan.h == h]
            expected = {f"fold{h}_{s}_{p.config}_{p.steps}" for p in parts.itertuples() for s in SEEDS}
            assert set(saved.files) == expected
            for seed in SEEDS:
                for mode, picks in parts.groupby("mode"):
                    bank = {
                        p.arm: saved[f"fold{h}_{seed}_{p.config}_{p.steps}"] for p in picks.itertuples()
                    }
                    assert all(
                        v.shape == (len(held), len(names)) and np.isfinite(v).all()
                        for v in bank.values()
                    )
                    for person, ix in held.groupby("person").indices.items():
                        y = held.y.values[ix]
                        ok = {}
                        for arm, z in bank.items():
                            if arm == "LS10":
                                continue
                            logits = z[ix]
                            ok[arm] = logits.argmax(1) == y
                            # metrics() also computes transitions to two legacy references. Only keep absolute scores.
                            pred = logits.argmax(1)
                            vals = metrics(y, logits, pred, pred, names)
                            rank = 1 + (logits > logits[np.arange(len(y)), y, None]).sum(1)
                            vals["top2"] = 100 * (rank <= 2).mean()
                            yield (
                                "level",
                                [ds, h, seed, person, mode, arm, len(ix), *[vals[k] for k in MEASURES]],
                            )
                        labels = list(ok)
                        codes = {name: i for i, name in enumerate(labels)}
                        hits = np.stack(list(ok.values())).astype(float)
                        changed = (hits @ (1 - hits).T) * (100 / len(y))
                        for l, r in comparisons(mode):
                            i, j = codes[l], codes[r]
                            yield (
                                "flow",
                                [ds, h, seed, person, mode, l, r, changed[i, j], changed[j, i]],
                            )


def analyze(people, flows):
    rows = []
    for mode, df in people.groupby("mode"):
        x = df.set_index(["arm", *ID])[MEASURES].sort_index()
        d = flows[flows["mode"] == mode].set_index(["left", "right", *ID])[["fix", "harm"]].sort_index()
        assert x.index.is_unique and d.index.is_unique and not x.isna().any().any()
        counts = df.groupby(["ds", "h"]).person.nunique()
        draws = {ds: weights(ds, counts.loc[ds].to_numpy()) for ds in LABELS}
        # The same fold and seed draws are used for every arm in a dataset.
        boot = {}
        for arm, block in x.F1.groupby("arm"):
            cells = block.groupby(["ds", "h", "seed"]).mean()
            boot[arm] = np.mean([draws[ds] @ cells.loc[ds].to_numpy() for ds in LABELS], axis=0)
        for left, right in comparisons(mode):
            v = x.loc[left] - x.loc[right]
            v = v.join(d.loc[(left, right)], validate="1:1")
            assert len(v) == 112 * 6
            np.testing.assert_allclose(v.acc, v.fix - v.harm, rtol=0, atol=1e-8)
            means = v.groupby("ds").mean()
            pp = v.groupby(["ds", "person"]).F1.mean()
            folds = v.groupby(["ds", "h"]).F1.mean()
            seeds = v.groupby(["ds", "seed"]).F1.mean().groupby("seed").mean()
            leave_one = (means.F1.sum() - means.F1) / 3
            lo, hi = np.quantile(boot[left] - boot[right], [0.025, 0.975])
            rows.append(
                dict(
                    mode=mode,
                    left=left,
                    right=right,
                    **means.mean().to_dict(),
                    **means.F1.to_dict(),
                    lo=lo,
                    hi=hi,
                    people_up=(pp > 1e-9).sum(),
                    people_down=(pp < -1e-9).sum(),
                    folds_up=(folds > 1e-9).sum(),
                    seeds_up=(seeds > 1e-9).sum(),
                    loo_min=leave_one.min(),
                    loo_max=leave_one.max(),
                    seed_min=seeds.min(),
                    seed_max=seeds.max(),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    RESULT.mkdir(exist_ok=True)
    raw = {"level": [], "flow": []}
    for ds in LABELS:
        for key, row in records(ds):
            raw[key].append(row)
    people = pd.DataFrame(raw["level"], columns=ID + ["mode", "arm", "windows", *MEASURES])
    flows = pd.DataFrame(raw["flow"], columns=ID + ["mode", "left", "right", "fix", "harm"])
    assert (people.groupby(["mode", "arm"]).size() == 112 * 6).all()
    assert (people.groupby(["mode", "arm", "seed"]).windows.sum() == 38267).all()
    by = people.groupby(["mode", "arm", "ds"])[MEASURES].mean().reset_index()
    avg = by.groupby(["mode", "arm"])[MEASURES].mean().reset_index().assign(ds="All")
    summary = pd.concat([avg, by]).sort_values(["mode", "ds", "F1"], ascending=[True, True, False])
    pairs = analyze(people, flows)
    for name, df in [
        ("levels.csv", summary),
        ("differences.csv", pairs),
        ("people.csv.gz", people),
        ("transitions.csv.gz", flows),
    ]:
        df.to_csv(RESULT / name, index=False, float_format="%.11g")
    print(
        summary.query("mode=='tuned' and ds=='All'")[["arm", "F1", "acc", "NLL", "top2"]]
        .round(5)
        .to_string(index=False)
    )
