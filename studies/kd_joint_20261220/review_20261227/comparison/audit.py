"""Compare conditional ranking gains with net first-choice corrections and check matched GPU replays."""
import numpy as np
import pandas as pd

from score_round import HERE, RESULT, LABELS, SEEDS, load_plan, manifest
from score import M, read

PAIRS = [
    ("Signal", "Mass"),
    ("Signal", "KD"),
    ("Mass", "KD"),
    ("Shared", "P2Match"),
    ("Pair", "ZeroMatch"),
    ("Cone", "ReP2"),
    ("Shared", "Mass"),
    ("Shared", "Low"),
    ("Mass", "Low"),
    ("Math64", "Base64"),
]
ANCHOR = {
    "KD25": "KD_0",
    "DKD25": "DKD_0",
    "P2": "P2_0",
    "Signal": "Signal_0",
    "Residual": "Residual_0",
    "Mass": "Mass_0",
    "Raw50": "Raw50_0",
    "CE": "CE",
    "DIST": "DIST_0",
}


def replay(ds):
    budget = pd.read_csv(M / "steps.csv").query("ds==@ds").set_index("h")
    matched = 0
    for held, s, old in read("common", ds):
        h = held.h.iat[0]
        with np.load(HERE / "outer" / f"{ds}_{h}.npz", allow_pickle=False) as new:
            for name, config in ANCHOR.items():
                key = f"fold{h}_{s}_{config}_{budget.loc[h,'steps']}"
                if key in new and name in old:
                    np.testing.assert_array_equal(new[key], old[name])
                    matched += 1
    return matched


def pair_support(ds):
    inner = pd.concat([pd.read_csv(x) for x in (HERE / "validation").glob(f"{ds}_??_audit.csv")])
    outer = pd.concat([pd.read_csv(HERE / "outer" / f"{ds}_{h}.csv") for h in range(4)])

    def fixed50(t):
        return t[t.configs.str.split().map(lambda x: "Pair_2" in x)]

    x, y = fixed50(inner), fixed50(outer)
    # 1200 only permutes the first 600 batches for a second pass, leaving coverage unchanged.
    assert len(x) == 12 and set(x.n) == {1200} and len(y) == 24 and set(y.n) <= {600, 1200}
    for h in range(4):
        a = x[(x.a != h) & (x.b != h)]
        b = y[y.h == h]
        assert len(a) == len(b) == 6
        yield [ds, h, a.coverage.mean(), b.coverage.mean(), a.trace.mean(), b.trace.mean()]


def decompose(ds):
    plan = load_plan(ds)
    for h, ev in manifest(ds).groupby("h"):
        picks = plan[(plan.h == h) & (plan["mode"] == "tuned")]
        y = ev.y.to_numpy()
        with np.load(HERE / "outer" / f"{ds}_{h}.npz", allow_pickle=False) as f:
            for seed in SEEDS:
                scores = {}
                for row in picks.itertuples():
                    if not any(row.arm in ab for ab in PAIRS):
                        continue
                    z = f[f"fold{h}_{seed}_{row.config}_{row.steps}"].astype(float)
                    truth = z[np.arange(len(y)), y]
                    rank = 1 + (z > truth[:, None]).sum(1)
                    scores[row.arm] = (
                        z.argmax(1),
                        (rank <= 2).astype(int),
                        np.logaddexp.reduce(z, axis=1) - truth,
                    )
                for left, right in PAIRS:
                    a, ta, la = scores[left]
                    b, tb, lb = scores[right]
                    both_wrong = (a != y) & (b != y)
                    both_right = (a == y) & (b == y)
                    top = 100 * (ta - tb)
                    nll = la - lb
                    values = np.stack(
                        [
                            top,
                            top * both_wrong,
                            top * both_wrong * (a == b),
                            nll,
                            nll * both_right,
                            nll * both_wrong,
                            nll * (a == b),
                            100 * ((a == y) & (b != y)),
                            100 * ((a != y) & (b == y)),
                        ]
                    )
                    for ix in ev.groupby("person").indices.values():
                        yield [ds, left, right, *values[:, ix].mean(1)]


def native_actions():
    """Partition the exact native F1 difference, keeping the original weight for each stair direction."""
    p = pd.read_csv(RESULT / "people.csv.gz").query("mode=='tuned'")
    metrics = ["walk", "run", "sit", "stand", "stairs_native"]
    f = p.set_index(["arm", "ds", "h", "person", "seed"])[["F1", *metrics]].sort_index()
    for left, right in PAIRS:
        diff = f.loc[left] - f.loc[right]
        changes = diff.groupby(["ds", "person"]).F1.mean()
        means = changes.groupby("ds").transform("mean")
        n = changes.groupby("ds").transform("size")
        without = changes.groupby("ds").mean().mean() + (means - changes) / (4 * (n - 1))
        by = diff.groupby("ds").mean()
        k = pd.Series({ds: len(names.split()) for ds, names in LABELS.items()})
        parts = by[metrics].div(k, axis=0)
        parts["stairs_native"] *= k - 4
        np.testing.assert_allclose(parts.sum(axis=1), by.F1, atol=1e-7, rtol=0)
        yield dict(
            left=left,
            right=right,
            F1=by.F1.mean(),
            **parts.mean().to_dict(),
            omit_one_person_min=without.min(),
            omit_one_person_max=without.max(),
        )


def selection_stability(ds):
    """Refit the selector on either validation seed. No alternative outer outcome is selected."""
    from choose import POOLS
    from itertools import combinations

    raw = pd.concat(
        [
            pd.read_csv(HERE / folder / f"{ds}_{a}{b}.csv.gz")
            for folder in ("validation", "reference/validation")
            for a, b in combinations(range(4), 2)
        ]
    )
    raw = raw[raw.config != "LS10_0"].copy()
    assert not raw.duplicated(["h", "person", "seed", "config", "steps"]).any()
    assert raw.groupby(["h", "person", "seed"]).size().eq(160).all()
    assert np.all(np.sort(raw[["a", "b", "v", "h"]], axis=1) == np.arange(4))
    raw["arm"] = raw.config.str.split("_").str[0]
    raw["rank"] = raw.config.str.split("_").str[1].fillna("0").astype(int)
    locks = load_plan(ds)
    for h, group in raw.groupby("h"):
        grid = group.groupby(["config", "arm", "rank", "steps", "seed"]).F1.mean().unstack()
        grid["both"] = grid.mean(1)
        grid = grid.reset_index()
        for name, arms in {**POOLS, **{k: [k] for k in grid.arm.unique()}}.items():
            q = grid[grid.arm.isin(arms)].copy()
            q["order"] = q.arm.map(arms.index)
            winners = [
                q.sort_values([s, "steps", "order", "rank"], ascending=[False, True, True, True]).iloc[0]
                for s in (24101, 24102, "both")
            ]
            a, b, win = winners
            same = 0.5 * (a[24101] + b[24102])
            swap = 0.5 * (a[24102] + b[24101])
            assert same >= swap - 1e-10
            lock = locks[(locks.h == h) & (locks["mode"] == "tuned") & (locks.arm == name)]
            assert len(lock) == 1 and lock.config.iat[0] == win.config and lock.steps.iat[0] == win.steps
            yield [
                ds,
                h,
                name,
                a.config,
                a.steps,
                b.config,
                b.steps,
                win.config,
                win.steps,
                a.arm == b.arm,
                a.config == b.config and a.steps == b.steps,
                same,
                swap,
                same - swap,
            ]


if __name__ == "__main__":
    pd.DataFrame(native_actions()).to_csv(RESULT / "native_actions.csv", index=False)
    stability = pd.DataFrame(
        [x for ds in LABELS for x in selection_stability(ds)],
        columns=("ds h method config_24101 step_24101 config_24102 step_24102 locked steps "
                 "same_arm same_config fit_seed_F1 swapped_seed_F1 seed_gap").split(),
    )
    stability.to_csv(RESULT / "selection.csv", index=False)
    mid = pd.DataFrame(
        [x for ds in LABELS for x in pair_support(ds)],
        columns="ds h inner_coverage outer_coverage inner_trace outer_trace".split(),
    )
    mid.to_csv(RESULT / "coverage.csv", index=False)
    fields = "top2 top2_both_wrong top2_same_wrong NLL NLL_both_right NLL_both_wrong NLL_same fix harm".split()
    data = pd.DataFrame(
        [x for ds in LABELS for x in decompose(ds)], columns=["ds", "left", "right"] + fields
    )
    assert len(data) == 112 * 6 * len(PAIRS)
    by = data.groupby(["ds", "left", "right"]).mean()
    avg = by.groupby(["left", "right"]).mean()
    basic = pd.read_csv(RESULT / "differences.csv").query("mode=='tuned'").set_index(["left", "right"])
    for key in ("top2", "NLL", "fix", "harm"):
        np.testing.assert_allclose(avg[key], basic.loc[avg.index, key], rtol=0, atol=1e-8)
    pd.concat([avg.reset_index().assign(ds="All"), by.reset_index()]).to_csv(
        RESULT / "mechanism.csv", index=False
    )
    print(avg.round(5).to_string())
    print("Exact matches with earlier GPU predictions", {ds: replay(ds) for ds in LABELS})
