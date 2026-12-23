"""Rebuild the two static-block paths from the saved window predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from source_effects import K, P, PAIR, SEEDS, weight_draw

SRC = Path(__file__).resolve().parent / "sources"
OUT = SRC / "ceiling"


def metrics(y, p):
    cm = np.bincount(6 * y + p, minlength=36).reshape(6, 6)
    f = 200 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
    return np.array([100 * cm[2, :2].sum() / cm[2].sum(), f.mean(), f[2]])


def main():
    log = pd.read_csv(OUT / "training.csv")
    assert len(log) == 24 and log.replayed.all() and log.mean_error.max() < 1e-7
    df = pd.read_csv(K / "selection/results/MOT/evaluation.csv.gz")
    rows = []
    with np.load(OUT / "MOT.npz") as mid, np.load(SRC / "MOT_refined.npz") as aux, np.load(
        P / "MOT.npz"
    ) as top, np.load(PAIR / "MOT.npz") as bot:
        for h, d in df.groupby("fold"):
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                last = top[stem + "P2"].argmax(1)
                for i in (1, 2, 3):
                    key = stem + f"swap{i}"
                    for stage, a, c in [
                        ("first", bot[key].argmax(1), aux[key + "_8"]),
                        ("last", aux[key + "_7"], last),
                    ]:
                        b = mid[stem + stage + str(i)].argmax(1)
                        for person, ix in d.groupby("person").indices.items():
                            lo, z, hi = [metrics(d.y.values[ix], v[ix]) for v in (a, b, c)]
                            for label, delta in [("ceiling", z - lo), ("within", hi - z), ("full", hi - lo)]:
                                rows.append((h, person, seed, i, stage, label, *delta))
    columns = ["walk_to_stairs", "macro", "walk"]
    tab = pd.DataFrame(rows, columns=["h", "person", "seed", "draw", "stage", "delta"] + columns)
    ref = (
        pd.read_csv(SRC / "effects.csv").query("panel=='MOT' and source=='rest_static'").set_index("outcome")
    )
    means = tab.groupby(["stage", "delta"])[columns].mean()
    for stage, frame in means.groupby(level=0):
        np.testing.assert_allclose(frame.loc[(stage, "full")], ref.loc[columns, stage], atol=1e-9)
    rng = np.random.default_rng(61223)
    weights = weight_draw(rng, 24)
    seeds = weight_draw(rng, 6)
    out = []
    for (stage, delta), f in tab.groupby(["stage", "delta"]):
        for col in columns:
            v = f.groupby(["person", "seed"])[col].mean().unstack().to_numpy()
            lo, hi = np.quantile(((weights @ v) * seeds).sum(1), [0.025, 0.975])
            draws = f.groupby("draw")[col].mean()
            out.append(
                (
                    stage,
                    delta,
                    col,
                    v.mean(),
                    lo,
                    hi,
                    (v.mean(1) > 1e-9).sum(),
                    (v.mean(0) > 1e-9).sum(),
                    *draws,
                )
            )
    summary = pd.DataFrame(
        out, columns="stage delta outcome mean lo hi people_up seeds_up draw1 draw2 draw3".split()
    )
    summary.to_csv(OUT / "effects.csv", index=False)
    print(summary[summary.outcome != "walk"].round(4).to_string(index=False))
    print(
        log.blocked_weight.max(),
        (log.filter(like="static_ratio") - 1).abs().max().max(),
        log.filter(like="static_weight_diff").max().max(),
    )


if __name__ == "__main__":
    main()
