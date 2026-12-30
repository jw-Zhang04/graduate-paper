"""Decompose existing outer NLLs, preserving the Stage 5 person and seed weights."""
from pathlib import Path

import numpy as np
import pandas as pd

from stage5_report import boot_weights, macro

HERE = Path(__file__).resolve().parent
LIBRARIES = {"AICOS": 22, "MOT": 24, "WISDM": 48}
SEEDS = (9101, 9102, 9103, 9201, 9202, 9203)
METRICS = ["F1", "NLL", "pair", "rest", "union_inside", "union_rest", "rival_change_pct", "accuracy_pp"]


def split(logits, y):
    """Return log odds against truth, strongest wrong class, total and binary NLL."""
    i = np.arange(len(y))
    odds = logits - logits[i, y, None]
    total = np.logaddexp.reduce(odds, axis=1)
    odds[i, y] = -np.inf
    c = odds.argmax(1)
    pair = np.logaddexp(0., odds[i, c])
    return odds, c, total, pair


def difference(left, right):
    a, c, na, pa = left
    b, d, nb, pb = right
    i = np.arange(len(c))
    # Use the same union on both sides. Count a shared rival only once.
    ua = np.where(c == d, pa, np.logaddexp(pa, a[i, d]))
    ub = np.where(c == d, pb, np.logaddexp(pb, b[i, c]))
    n, p, u = na - nb, pa - pb, ua - ub
    return np.column_stack((n, p, n-p, u, n-u, 100.*(c != d)))


def collect(stage):
    selected = stage == "performance"
    folder = HERE / "runs" / ("performance/outer" if selected else "fixed")
    if selected:
        temps = pd.read_csv(HERE / "runs/analysis/performance_review/source_temperatures.csv")
        temps = temps.set_index(["ds", "h", "width", "arm"], verify_integrity=True)["T"]
    ref = pd.read_csv(HERE / "results" / stage / "scores_person_seed.csv.gz", dtype={"budget": str})
    ref = ref[ref.ds.isin(LIBRARIES)]
    ls = "LS" if selected else "LS10"
    pairs = [("Prior3", ls), ("Prior6", ls), ("Prior6", "Prior3"),
             ("SFixed6", "Prior6"), ("SFixed6", "Prior3"), ("SFixed6", "SFixed3")]
    if selected:
        pairs += [("Prior6", "KD"), ("Prior6", "LowKD"), ("Prior3", "LowKD")]
    for (ds, h, seed, w, budget), block in ref.groupby(["ds", "fold", "seed", "width", "budget"]):
        suffix = "" if selected else "_" + budget
        rotations = [] if selected else [f"Rot{i}" for i in range(1, 4 if ds == "WISDM" else 5)]
        contrasts = pairs + ([("Prior6", "RotMean"), ("LS10", "RotMean")] if rotations else [])
        arms = sorted(set(sum(pairs, ()))) + rotations
        with np.load(folder / f"{ds}_{h}_{seed}{suffix}_w{w}.npz", allow_pickle=False) as f:
            who, y = f["person"], f["y"].astype(int)
            z = {a: f[a].astype(float) for a in arms}
        people, ix, counts = np.unique(who, return_inverse=True, return_counts=True)
        tab = block.set_index(["arm", "person"], verify_integrity=True)
        preds, hit = {}, {}
        for a in arms:
            k = z[a].shape[1]
            cm = np.bincount(ix*k*k + y*k + z[a].argmax(1), minlength=len(people)*k*k)
            preds[a] = np.array([macro(x) for x in cm.reshape(-1, k, k)])
            hit[a] = 100. * (z[a].argmax(1) == y)
            expected = tab.loc[a].loc[people]
            np.testing.assert_array_equal(counts, expected.windows)
            np.testing.assert_allclose(preds[a], expected.F1, atol=1e-8, rtol=0)
        for scale in (["raw", "source_T"] if selected else ["raw"]):
            parts = {}
            for a in arms:
                t = 1. if scale == "raw" else temps[ds, h, w, a]
                assert np.isfinite(t) and t > 0
                parts[a] = split(z[a]/t, y)
                got = np.bincount(ix, weights=parts[a][2])/counts
                key = "NLL" if scale == "raw" else "NLL_T"
                np.testing.assert_allclose(got, tab.loc[a].loc[people, key], atol=1e-8, rtol=0)
            for a, b in contrasts:
                # For the entropy control, average measurements over all rotations, never logits.
                baselines = rotations if b == "RotMean" else [b]
                delta = np.mean([np.column_stack((difference(parts[a], parts[r]), hit[a]-hit[r]))
                                 for r in baselines], axis=0)
                f1_delta = preds[a] - np.mean([preds[r] for r in baselines], axis=0)
                totals = np.zeros((len(people), delta.shape[1]))
                np.add.at(totals, ix, delta)
                for p, f1, row in zip(people, f1_delta, totals/counts[:, None]):
                    yield (budget, w, scale, a+"-"+b, ds, p, seed, f1, *row)


def summarize():
    groups = ["budget", "width", "scale", "contrast"]
    draws = boot_weights({ds: range(n) for ds, n in LIBRARIES.items()}, 10000)
    for stage in ("fixed", "performance"):
        df = pd.DataFrame(collect(stage), columns=groups+["ds", "person", "seed"]+METRICS)
        for keys, block in df.groupby(groups):
            by_person = block.groupby(["ds", "person"])
            assert by_person.seed.apply(lambda s: tuple(sorted(s)) == SEEDS).all()
            people = by_person[METRICS].mean()
            assert people.groupby(level=0).size().to_dict() == LIBRARIES
            means = people.groupby(level=0).mean()
            by_seed = block.groupby(["ds", "seed"])[METRICS].mean()
            for ds in [*LIBRARIES, "main3"]:
                if ds == "main3":
                    mean = means.mean()
                    seeds = by_seed.groupby("seed").mean()
                    boot = np.mean([draws[d] @ people.loc[d].values for d in LIBRARIES], axis=0)
                else:
                    mean, seeds = means.loc[ds], by_seed.loc[ds]
                    boot = draws[ds] @ people.loc[ds].values
                result = dict(zip(groups, keys), ds=ds, **mean.to_dict())
                for j, col in enumerate(METRICS[:4]):
                    result[col+"_lo"], result[col+"_hi"] = np.quantile(boot[:, j], [.025, .975])
                    result[col+"_better_seeds"] = int((seeds[col] > 0 if j == 0 else seeds[col] < 0).sum())
                yield result


if __name__ == "__main__":
    pd.DataFrame(summarize()).to_csv(HERE / "decision_loss.csv", index=False, float_format="%.10g")
