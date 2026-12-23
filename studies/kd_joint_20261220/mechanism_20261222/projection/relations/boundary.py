"""Post-hoc separation of rank and decision-count changes, never used in training."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
PAIR = P / "pairing"
K = P.parents[1]
SEEDS = (9101, 9102, 9103, 9201, 9202, 9203)


def ordered(z, y, which, source):
    # Max margin over ALL rival classes so sign agrees with the deployed multiclass decision.
    yes = np.isin(np.arange(z.shape[1]), which)
    pred = yes[z.argmax(1)]
    gap = z[:, yes].max(1) - z[:, ~yes].max(1)
    order = np.lexsort((np.arange(len(y)), ~pred, -gap))
    n = int(pred.sum())
    assert pred[order[:n]].all() and not pred[order[n:]].any()
    target = yes[y]
    from_class = y == source
    hits = np.r_[0, np.cumsum(target[order])]
    fp = np.r_[0, np.cumsum(from_class[order])]
    size = np.arange(len(y) + 1)
    curve = np.stack(
        [
            200 * hits / (size + target.sum()),
            100 * hits / target.sum(),
            100 * fp / from_class.sum(),
            100 * size / len(y),
        ],
        axis=1,
    )
    return n, curve


def split(high, low):
    nh, h = high
    nl, l = low
    rank = 0.5 * ((h[nh] - l[nh]) + (h[nl] - l[nl]))
    count = 0.5 * ((h[nh] - h[nl]) + (l[nh] - l[nl]))
    net = h[nh] - l[nl]
    np.testing.assert_allclose(count + rank, net, atol=1e-10)
    return np.column_stack((net, rank, count))


def panel(ds):
    df = pd.read_csv(K / "selection/results" / ds / "evaluation.csv.gz")
    ku = ds == "KU"
    other = PAIR / "sensors" if ku else PAIR
    pairs = (
        [("run", [3], 2), ("stand", [4], 5), ("sit", [5], 4)]
        if ku
        else [("walk", [2], 0), ("stairs", [0, 1], 2), ("down", [0], 2), ("up", [1], 2)]
    )
    controls = ["orig"] if ku else ["swap1", "swap2", "swap3"]
    rows = []
    with np.load(P / f"{ds}.npz") as a, np.load(other / f"{ds}.npz") as b:
        for h in range(4):
            dd = df[df.fold == h].reset_index(drop=True)
            for s in SEEDS:
                stem = f"fold{h}_{s}_"
                top = a[stem + "P2"].astype(float)
                low = [b[stem + n].astype(float) for n in controls]
                for u, ix in dd.groupby("person").indices.items():
                    y = dd.y.values[ix]
                    for action, which, source in pairs:
                        high = ordered(top[ix], y, which, source)
                        diff = np.mean([split(high, ordered(z[ix], y, which, source)) for z in low], axis=0)
                        for label, result in zip(["F1", "recall", "incoming", "share"], diff):
                            rows.append((ds, u, h, s, action, source, label, *result))
    data = pd.DataFrame(rows, columns="panel person h seed action source metric net rank count".split())
    ref = pd.read_csv(PAIR / "actions.csv")
    ref = ref[(ref.panel == ds) & (ref.pair == ("P2-Acc" if ku else "P2-swap"))].set_index("action")
    for a in data.action.unique():
        if a != "stairs":
            d = data[data.action == a].groupby("metric").net.mean()
            np.testing.assert_allclose(
                d[["F1", "recall"]], ref.loc[a, ["F1", "recall"]].astype(float), atol=1e-9
            )
    return data


if __name__ == "__main__":
    data = pd.concat([panel(ds) for ds in ["KU", "MOT"]])
    idx = ["panel", "action", "source", "metric"]
    out = data.groupby(idx)[["net", "rank", "count"]].mean()
    for unit in ["person", "seed", "h"]:
        vals = data.groupby(idx + [unit])[["net", "rank", "count"]].mean()
        for name, counts in [("up", vals > 1e-9), ("down", vals < -1e-9)]:
            out = out.join(counts.groupby(level=idx).sum().add_suffix("_" + unit + "_" + name))
    out.to_csv(HERE / "sources" / "boundary.csv")
    print(out[["net", "rank", "count"]].round(4))
