"""Reweight frozen held-person predictions. Never resample windows or refit models."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ACTIONS = ["walk", "run", "sit", "stand", "stairs"]
ARMS = ["LS10", "P2", "Residual", "Signal", "Shrink"]
KEY = ["ds", "h", "person", "seed"]


def profiles(names):
    n = len(names)
    yield "equal", np.full(n, 1 / n)
    for i, name in enumerate(names):
        for pct in (50, 80):
            p = np.full(n, (1 - pct / 100) / (n - 1))
            p[i] = pct / 100
            yield f"{name}_{pct}", p


def summarize(mode, parts):
    data = pd.read_csv(HERE.parent / f"{mode}_people.csv.gz")
    t = data[data.arm.isin(ARMS)].sort_values(KEY + ["arm"]).copy()
    assert t.groupby(KEY).arm.nunique().eq(len(ARMS)).all() and len(t) == 112 * 6 * len(ARMS)
    # Saved rates are rounded. Reconstruct integer counts before changing the priors.
    n = np.stack([t[a+"_d"] - t[a+"_tp"] - t[a+"_fp"] for a in ACTIONS], axis=1)
    assert (n > 0).all() and n.sum() == 38267 * 6 * len(ARMS)
    assert (n.reshape(-1, len(ARMS), 5) == n[::len(ARMS), None, :]).all()
    cm = np.zeros((len(t), 5, 5))
    for i, a in enumerate(ACTIONS):
        for j, b in enumerate(ACTIONS):
            cm[:, i, j] = t[a+"_tp"] if i == j else np.rint(t[a+"_to_"+b] * n[:, i] / 100)
    np.testing.assert_array_equal(cm.sum(2), n)
    np.testing.assert_array_equal(cm.sum(1), np.stack([t[a+"_tp"] + t[a+"_fp"] for a in ACTIONS], 1))
    rates = cm / n[:, :, None]

    def totals(f1, acc):
        return (t.assign(macro=f1, accuracy=acc)
                .groupby(["ds", "arm"])[["macro", "accuracy"]].mean())

    def rows(ds_scores, family, case):
        for (ds, arm), v in ds_scores.iterrows():
            yield [mode, family, case, ds, arm, v.macro, v.accuracy]

    for case, p in [("observed", n / n.sum(1, keepdims=True)), *profiles(ACTIONS)]:
        weighted = rates * np.broadcast_to(p, n.shape)[:, :, None]
        tp = weighted.diagonal(axis1=1, axis2=2)
        f1 = 200 * tp / (weighted.sum(1) + weighted.sum(2))
        if case == "observed":
            np.testing.assert_allclose(f1, t[ACTIONS], atol=1e-7, rtol=0)
        scores = totals(f1.mean(1), 100 * tp.sum(1))
        yield from rows(scores, "action5", case)
        yield from rows(pd.concat({"All": scores.groupby("arm").mean()}), "action5", case)

    # The four models were fitted separately. Change only the published native-score weights.
    native = totals(t.F1, t.acc)
    parts["dataset_F1"][mode] = native.macro.unstack("arm")
    recall = pd.DataFrame(100 * rates.diagonal(axis1=1, axis2=2), index=t.index, columns=ACTIONS)
    parts["action_accuracy"][mode] = (recall.groupby([t.ds, t.arm]).mean()
                                      .groupby("arm").mean().T)
    names = native.index.levels[0]
    for case, weights in profiles(names):
        avg = sum(w * native.loc[ds] for ds, w in zip(names, weights))
        yield from rows(pd.concat({"All": avg}), "dataset_native", case)


def bounds(parts):
    # Maximize the minimum signed gain across training settings, with one common mixture.
    for metric, frames in parts.items():
        for arm in ("P2", "Residual", "Signal"):
            delta = pd.DataFrame({m: f[arm] - f.LS10 for m, f in frames.items()})
            n = len(delta)
            fit = linprog([0] * n + [-1], A_ub=np.c_[-delta.T, np.ones(3)], b_ub=np.zeros(3),
                          A_eq=[[1] * n + [0]], b_eq=[1], bounds=[(0, 1)] * n + [(None, None)])
            assert fit.success, fit.message
            w, limit = fit.x[:-1], fit.x[-1]
            dual = -fit.ineqlin.marginals
            # A convex average of settings upper-bounds their minimum for any mixture.
            np.testing.assert_allclose([w.sum(), dual.sum(), (w @ delta).min(), (delta @ dual).max()],
                                       [1, 1, limit, limit], atol=1e-8, rtol=0)
            assert min(w.min(), dual.min()) >= -1e-9
            for name, share in zip(delta.index, w):
                yield [metric, arm, name, *delta.loc[name], share, limit, *dual]


if __name__ == "__main__":
    parts = {"dataset_F1": {}, "action_accuracy": {}}
    table = pd.DataFrame([row for m in ("new", "bridge", "old") for row in summarize(m, parts)],
                         columns="mode family case ds arm macro_F1 accuracy".split())
    keys = ["mode", "family", "case", "ds"]
    for col in ("macro_F1", "accuracy"):
        ref = table[table.arm == "LS10"].set_index(keys)[col]
        table[col + "_vs_LS10"] = table[col] - ref.reindex(table.set_index(keys).index).to_numpy()
    table.to_csv(HERE / "scores.csv", index=False, float_format="%.9f")
    pd.DataFrame(bounds(parts), columns="metric arm component new bridge old weight limit dual_new dual_bridge dual_old".split()
                 ).to_csv(HERE / "mixture_bounds.csv", index=False, float_format="%.10f")
