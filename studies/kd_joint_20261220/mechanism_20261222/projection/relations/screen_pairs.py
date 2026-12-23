"""Training-only factorial screen with full inner fits. No outer predictions read."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
from time import perf_counter
import sys
import numpy as np
import pandas as pd

from gates import edges, plan, apply

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "joint"))
from fit_joint import base, projected, teacher_parts, FOLDS, torch, streams, appearances, ce, solve
from allocation import inputs, tables, ROOT
from strength.support import ARCHIVE
from train_pairs import transformed

SEEDS_IN = [24101, 24102]
N = 600


def load(ds):
    if ds == "AICOS":
        d, _ = tables(ds)
        with TemporaryDirectory() as tmp:
            path = (ROOT / "independent_20261222/results/signals.npz").relative_to(ROOT.parents[1])
            run(
                [
                    "tar",
                    "-xf",
                    str(ARCHIVE / "independent_20261222.tar.zst"),
                    "-C",
                    tmp,
                    "--strip-components=4",
                    path.as_posix(),
                ],
                check=True,
            )
            with np.load(Path(tmp) / "signals.npz") as f:
                raw = f["six"]
    else:
        d, _, raw, _, _, _ = inputs(ds)
    assert d.groupby("person").fold.nunique().eq(1).all()
    x = torch.from_numpy(ce.worker_args(d.assign(**{"eval": False}), raw, {})[0])
    return d, x, raw


def screen(ds):
    start = perf_counter()
    d, x, raw = load(ds)
    k = d.y.nunique()
    X = ce.train.teacher_features(raw)
    # Each scoring teacher has access to just one fit fold.
    forests = {}
    for v in FOLDS:
        idx = d.fold == v
        forest = ce.train.ExtraTreesClassifier(
            n_estimators=128,
            min_samples_leaf=5,
            criterion="entropy",
            max_features="sqrt",
            class_weight="balanced",
            random_state=7201,
        )
        forests[v] = forest.fit(X[idx], d.y.to_numpy()[idx])
        np.testing.assert_array_equal(forest.classes_, np.arange(k))
    obs, logs = [], []
    for a, b in combinations(FOLDS, 2):
        tr = d.fold.isin([a, b]).to_numpy()
        t = d[tr].reset_index(drop=True)
        val = d[~tr].reset_index(drop=True)
        assert set(t.person).isdisjoint(val.person) and len(val.fold.unique()) == 2
        key = 20 + 10 * a + b
        train = x[tr]
        weights = ce.weights(t.person.values, t.y.values, k)
        for seed in SEEDS_IN:
            pres = streams(train, key, seed, N, k)
            ids, six, alignment = transformed(raw[tr], key, seed, pres)
            frame, g, _ = appearances(t, ids)
            y = frame.y.to_numpy()
            w = weights[ids].reshape(N, -1)
            w = (w / w.sum(1, keepdims=True)).ravel()
            feats = ce.train.teacher_features(six)
            del six
            e = np.full((len(y), k), np.nan, dtype="float32")
            for scored, fit in ((a, b), (b, a)):
                ix = frame.fold.to_numpy() == scored
                assert not set(frame.person[ix]) & set(d.person[d.fold == fit])
                e[ix] = ce.train.soften(forests[fit].predict_proba(feats[ix]).astype("float32"))
            p, _, ls, _ = projected(teacher_parts(e, frame), frame, w)
            factor = plan(k, key, seed)
            arms = {"LS10": ls.astype("float32"), "P2": p.astype("float32")}
            err, limited = 0.0, 0
            for i, row in enumerate(factor):
                q, stats = apply(p, ls, g, y, w, row > 0)
                arms[str(i)] = q["Rel"]
                err = max(err, stats["mean_error"])
                limited += stats["limited"]
            # Two independent validations of the same models. Only v is visible when choosing for h.
            _, z, _, audit = solve(
                train,
                t,
                x[~tr].cuda(),
                key,
                seed,
                N,
                arms,
                a == 0 and b == 1 and seed == SEEDS_IN[0],
                presentations=pres,
                criterion=base.soft_ce,
            )
            pred = np.stack([v.argmax(1) for v in z.values()])
            logs.append(
                (ds, a, b, seed, len(t), len(val), alignment, err, limited, audit.get("matches_eager", False))
            )
            for (v, u), ix in val.groupby(["fold", "person"]).indices.items():
                (h,) = set(FOLDS) - {a, b, v}
                assert not set(d.person[d.fold == h]) & (set(t.person) | {u})
                y0 = val.y.values[ix]
                f1 = []
                for j in pred:
                    cm = np.bincount(k * y0 + j[ix], minlength=k * k).reshape(k, k)
                    f1.append(200 * np.mean(cm.diagonal() / (cm.sum(1) + cm.sum(0))))
                obs.append((ds, h, v, a, b, seed, u, *f1))
        print(ds, "inner train folds", a, b, round(perf_counter() - start, 1), flush=True)
    panel = pd.DataFrame(
        obs,
        columns=["panel", "h", "v", "a", "b", "seed", "person", "LS10", "P2"] + [str(i) for i in range(16)],
    )
    assert len(panel) == d.person.nunique() * 3 * len(SEEDS_IN)
    assert not panel.duplicated(["h", "seed", "person"]).any()
    return panel, logs


def select(tab):
    rows = []
    for (ds, h), data in tab.groupby(["panel", "h"]):
        k = 5 if ds == "WISDM" else 6
        score = []
        assert h not in set(data.v) | set(data.a) | set(data.b)
        for (v, a, b, seed), g in data.groupby(["v", "a", "b", "seed"]):
            assert {h, v, a, b} == set(FOLDS)
            d = plan(k, 20 + 10 * a + b, seed)
            values = g[[str(i) for i in range(16)]].to_numpy()
            diff = values @ d / 8
            np.testing.assert_allclose(
                diff[:, 0], values[:, d[:, 0] > 0].mean(1) - values[:, d[:, 0] < 0].mean(1), atol=1e-10
            )
            score.append(pd.DataFrame(diff).assign(v=v, seed=seed))
        scores = pd.concat(score)
        for j, (y, c) in enumerate(edges(k)):
            s = scores.groupby("seed")[j].mean().loc[SEEDS_IN]
            pos = int((scores.groupby("v")[j].mean() > 1e-9).sum())
            rows.append(
                dict(
                    panel=ds,
                    h=h,
                    y=y,
                    c=c,
                    seed1=s.iloc[0],
                    seed2=s.iloc[1],
                    folds_up=pos,
                    effect=s.mean(),
                    keep=bool(s.min() > 1e-9 and pos >= 2),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    base.setup()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    rows, history = [], []
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in ["KU", "MOT", "WISDM", "AICOS"]:
            df, logs = screen(ds)
            rows.append(df)
            history.extend(logs)
            pd.concat(rows).to_csv(HERE / "inner.csv.gz", index=False)
            pd.DataFrame(
                history, columns="panel a b seed train val alignment mean_error limited eager".split()
            ).to_csv(HERE / "inner_check.csv", index=False)
    torch.cuda.synchronize()
    selected = select(pd.concat(rows))
    assert len(selected) == 220
    selected.to_csv(HERE / "gates.csv", index=False)
    print(selected.groupby(["panel", "h"]).keep.sum().unstack())
