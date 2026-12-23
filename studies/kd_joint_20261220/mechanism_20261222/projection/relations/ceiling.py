"""MotionSense conditional exchanges at the ceiling of the tree teacher."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sources import data, base, labels, projected, teacher_parts, torch
from fit_pairing import permutation, DRAWS, fit_panel

HERE = Path(__file__).resolve().parent
DEST = HERE / "sources" / "ceiling"


def at_ceiling(e, y):
    cap = 1 / (1 + (e.shape[1] - 1) * np.sqrt(1e-9))
    p = e[np.arange(len(y)), y]
    assert p.max() < cap + 1e-7
    return np.isclose(p, cap, rtol=0, atol=1e-7)


def conditional(e, frame, w, seed, h):
    low, high, stats = labels(e, frame, w, seed, h)
    y = frame.y.to_numpy()
    flag = at_ceiling(e, y)
    static = y >= 4
    group = frame.groupby(["person", "y"]).ngroup().to_numpy() * 2 + flag
    raw = frame.groupby(list(frame.columns), sort=False, dropna=False).ngroup().to_numpy()
    # A group has a different-window derangement iff no raw window is a strict majority.
    ok = static.copy()
    for ix in frame[static].groupby(group[static]).groups.values():
        if np.unique(raw[ix], return_counts=True)[1].max() * 2 > len(ix):
            ok[ix] = False
    stats["blocked_weight"] = w[static & ~ok].sum() / w[static].sum()
    idx = np.flatnonzero(ok)
    _, g = np.unique(group[idx], return_inverse=True)
    out = {}
    ls = 0.9 * np.eye(e.shape[1])[y] + 0.1 / e.shape[1]

    def energy(q):
        return (w[static] * ((q[static] - ls[static]) ** 2).sum(1)).sum()

    for i, draw in enumerate(DRAWS, 1):
        pi = np.arange(len(y))
        pi[idx] = idx[permutation(g, raw[idx], w[idx], seed, h, draw)]
        assert (group == group[pi]).all() and not np.any(raw[idx] == raw[pi[idx]])
        q, _, _, err = projected(teacher_parts(e[pi], frame), frame, w)
        stats["mean_error"] = max(stats["mean_error"], err)
        stats[f"static_ratio{i}"] = energy(q) / energy(high)
        stats[f"static_weight_diff{i}"] = np.mean(abs(w[pi[static]] / w[static] - 1))
        for state, other in [("first", low[f"swap{i}"]), ("last", high)]:
            out[f"{state}{i}"] = np.where(static[:, None], q, other).astype("float32")
    return out, high, stats


if __name__ == "__main__":
    base.setup()
    DEST.mkdir(exist_ok=True)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    ref = pd.read_csv(HERE.parent / "training.csv").set_index(["panel", "h", "seed"])
    with TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        logs = fit_panel("MOT", data("MOT"), Path(tmp), ref, DEST, conditional)
    torch.cuda.synchronize()
    pd.DataFrame(logs).to_csv(DEST / "training.csv", index=False)
