"""Order-averaged effects of changing the training targets of each action block."""
from pathlib import Path
from itertools import permutations
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
PAIR = P / "pairing"
DEST = HERE / "sources"
K = P.parents[1]
sys.path[:0] = [str(P.parent), str(K)]
from projection.analyze import SEEDS, weight_draw
from independent_20261222.actions import LABELS

SWITCHES = {"KU": ["run", "stand", "rest"], "MOT": ["walk", "stairs", "rest"]}
KEYS = ["panel", "person", "h", "seed", "source", "outcome"]


def flat_order():
    # Four independent blocks. Saved states place the two rest blocks together first.
    order = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7]
    weights = np.zeros((4, 16))
    for seq in permutations(range(4)):
        i = 0
        for j in seq:
            weights[j, order[i]] -= 1 / 24
            i += 1 << j
            weights[j, order[i]] += 1 / 24
    return weights


def increments(mask):
    if mask == 0:
        yield 0, 7, 1.0
    elif mask in (8, 16):
        own, other = (8, 12) if mask == 8 else (12, 8)
        for u, v, w in increments(4):
            yield u, u + own, w / 2
            yield u + other, v, w / 2
    else:
        for u in range(8):
            if mask & u:
                continue
            yield u, u + mask, 1 / 3 if u in [0, 7 - mask] else 1 / 6


def panel(ds):
    df = pd.read_csv(K / "selection/results" / ds / "evaluation.csv.gz")
    names = LABELS[ds].split()
    k = len(names)
    ku = ds == "KU"
    path = PAIR / "sensors" if ku else PAIR
    controls = ["orig"] if ku else ["swap1", "swap2", "swap3"]
    rows = []
    edge = {}
    flat = flat_order()
    with np.load(P / f"{ds}.npz") as top, np.load(path / f"{ds}.npz") as low, np.load(
        DEST / f"{ds}.npz"
    ) as z, np.load(DEST / f"{ds}_refined.npz") as extra:
        for h in range(4):
            d = df[df.fold == h].reset_index(drop=True)
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                for name in controls:
                    pred = np.stack(
                        [low[stem + name]]
                        + [z[stem + name + f"_{m}"] for m in range(1, 7)]
                        + [top[stem + "P2"]]
                    ).argmax(2)
                    pred = np.concatenate(
                        [pred, np.stack([extra[stem + name + f"_{m}"] for m in range(4, 12)])]
                    )
                    for person, ix in d.groupby("person").indices.items():
                        y = d.y.values[ix]
                        mat = np.stack(
                            [np.bincount(y * k + p, minlength=k * k).reshape(k, k) for p in pred[:, ix]]
                        )
                        hit = np.diagonal(mat, axis1=1, axis2=2)
                        size = mat.sum(2)
                        den = size + mat.sum(1)
                        f = 200 * hit / den
                        metrics = np.column_stack(
                            (
                                f,
                                f.mean(1),
                                100 * hit / size,
                                100 * mat[:, 2, :2].sum(1) / size[:, 2],
                                100 * mat[:, 4, 5] / size[:, 4],
                            )
                        )
                        labels = (
                            names
                            + ["macro"]
                            + ["rec_" + a for a in names]
                            + ["walk_to_stairs", "stand_to_sit"]
                        )
                        alt = flat @ metrics
                        np.testing.assert_allclose(alt.sum(0), metrics[7] - metrics[0], atol=1e-9)
                        sensitivity = [alt.sum(0), alt[0], alt[1], alt[2] + alt[3], alt[2], alt[3]]
                        acc = []
                        for bit, src in zip(
                            [0, 1, 2, 4, 8, 16], ["total"] + SWITCHES[ds] + ["rest_dynamic", "rest_static"]
                        ):
                            effect = np.zeros(len(labels))
                            flow = np.zeros((k, k, 2))
                            for i, j, w in increments(bit):
                                effect += w * (metrics[j] - metrics[i])
                                delta = mat[j] - mat[i]
                                flow[:, :, 0] += 100 * w * delta / size[i, :, None]
                                credit = -100 * delta * (hit[j] + hit[i]) / (den[i] * den[j])
                                credit[np.diag_indices(k)] += (
                                    100 * (hit[j] - hit[i]) * (1 / den[i] + 1 / den[j])
                                )
                                flow[:, :, 1] += w * credit
                            np.testing.assert_allclose(flow[:, :, 1].sum(0), effect[:k], atol=1e-9)
                            acc.append(effect)
                            edge[ds, src] = edge.get((ds, src), 0.0) + flow / (
                                len(controls) * len(SEEDS) * df.person.nunique()
                            )
                            first = metrics[{8: 8, 16: 12}.get(bit, bit)] - metrics[0] if bit else effect
                            last = metrics[7] - metrics[{8: 15, 16: 11}.get(bit, 7 - bit)] if bit else effect
                            for outcome, value, x, b, four in zip(
                                labels, effect, first, last, sensitivity[len(acc) - 1]
                            ):
                                rows.append((ds, person, h, seed, src, outcome, value, x, b, four))
                        np.testing.assert_allclose(acc[0], np.sum(acc[1:4], axis=0), atol=1e-9)
                        np.testing.assert_allclose(acc[3], np.sum(acc[4:], axis=0), atol=1e-9)
    values = pd.DataFrame(rows, columns=KEYS + ["mean", "first", "last", "flat"]).groupby(KEYS).mean()
    edge_rows = [
        (key, src, a, b, *v[i, j])
        for (key, src), v in edge.items()
        for i, a in enumerate(names)
        for j, b in enumerate(names)
    ]
    return values, edge_rows


def summarize(values):
    rng = np.random.default_rng(20261223)
    out = []
    for ds, tab in values.groupby(level="panel"):
        u = weight_draw(rng, tab.index.get_level_values("person").nunique())
        s = weight_draw(rng, len(SEEDS))
        for (_, src, action), g in tab.groupby(level=["panel", "source", "outcome"]):
            z = g["mean"].unstack("seed")[SEEDS].to_numpy()
            lo, hi = np.quantile(((u @ z) * s).sum(1), [0.025, 0.975])
            mu = z.mean(1)
            leave = (mu.sum() - mu) / (len(mu) - 1)
            folds = g["mean"].groupby(level="h").mean()
            out.append(
                dict(
                    panel=ds,
                    source=src,
                    outcome=action,
                    mean=mu.mean(),
                    lo=lo,
                    hi=hi,
                    first=g["first"].mean(),
                    last=g["last"].mean(),
                    flat=g["flat"].mean(),
                    up=(mu > 1e-9).sum(),
                    down=(mu < -1e-9).sum(),
                    seeds_up=(z.mean(0) > 1e-9).sum(),
                    seeds_down=(z.mean(0) < -1e-9).sum(),
                    folds_up=(folds > 1e-9).sum(),
                    folds_down=(folds < -1e-9).sum(),
                    leave_min=leave.min(),
                    leave_max=leave.max(),
                )
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    datasets = sys.argv[1:] or ["KU", "MOT"]
    blocks = []
    edges = []
    for ds in datasets:
        obs, flow = panel(ds)
        blocks.append(obs)
        edges.extend(flow)
    detail = pd.concat(blocks)
    effects = summarize(detail)
    old = pd.read_csv(PAIR / "actions.csv")
    for ds in datasets:
        pair = "P2-Acc" if ds == "KU" else "P2-swap"
        ref = old[(old.panel == ds) & (old.pair == pair)].set_index("action")
        q = effects[(effects.panel == ds) & (effects.source == "total")].set_index("outcome")
        np.testing.assert_allclose(q.loc[ref.index, "mean"], ref.F1, atol=1e-9)
    focus = effects.query(
        "(panel=='KU' and outcome in ['macro','run','stand','stand_to_sit']) or (panel=='MOT' and outcome in ['macro','walk','walk_to_stairs'])"
    )
    print(focus.round(4).to_string(index=False))
    if len(datasets) == 2:
        detail.to_csv(DEST / "people.csv.gz", float_format="%.12g")
        effects.to_csv(DEST / "effects.csv", index=False)
        pd.DataFrame(edges, columns="panel source true predicted rate f1_points".split()).to_csv(
            DEST / "edges.csv", index=False
        )
