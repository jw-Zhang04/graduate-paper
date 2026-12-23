"""Matched same-person/activity row exchanges. Use the frozen GPU P2 runner."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "joint"))
from fit_joint import base, fit_panel, teacher_parts, projected, torch, SEEDS, FOLDS
from strength.support import archive

DRAWS = (612231, 612232, 612233)


def permutation(group, raw, w, seed, h, draw):
    rng = np.random.default_rng([draw, h, seed])
    order = np.lexsort((rng.random(len(w)), w, group))
    pi = np.empty_like(order)
    for ix in np.split(order, np.cumsum(np.bincount(group))[:-1]):
        blocks = max(1, len(ix) // 16)
        while True:
            try:
                for block in np.array_split(ix, blocks):
                    src = raw[block]
                    cost = rng.random((len(block), len(block)))
                    cost[src[:, None] == src] = np.inf
                    _, j = linear_sum_assignment(cost)
                    pi[block] = block[j]
                break
            except ValueError:  # A repeated raw window can occupy over half a block.
                if blocks == 1:
                    raise
                blocks //= 2
    assert np.array_equal(np.sort(pi), np.arange(len(pi)))
    assert np.array_equal(group, group[pi]) and not np.any(raw[pi] == raw)
    return pi


def labels(e, frame, w, seed, h):
    p2, _, ls, bound = projected(teacher_parts(e, frame), frame, w)
    group = frame.groupby(["person", "y"]).ngroup().to_numpy()
    # appearances() has repeated rows of the unmodified, unique source manifest.
    raw = frame.groupby(list(frame.columns), sort=False, dropna=False).ngroup().to_numpy()

    def energy(q):
        return np.average(((q - ls) ** 2).sum(1), weights=w)

    before = energy(p2)
    out = {}
    stats = dict(rms_to_ls=np.sqrt(before), mean_error=bound, windows=raw.max() + 1, count=len(e))
    for i, draw in enumerate(DRAWS, 1):
        pi = permutation(group, raw, w, seed, h, draw)
        q, _, _, err = projected(teacher_parts(e[pi], frame), frame, w)
        out[f"swap{i}"] = q.astype("float32")
        stats["mean_error"] = max(stats["mean_error"], err)
        stats[f"weight_diff{i}"] = np.mean(abs(w[pi] / w - 1))
        stats[f"energy_ratio{i}"] = energy(q) / before
        stats[f"rebalance_rms{i}"] = np.sqrt(np.average(((q - p2[pi]) ** 2).sum(1), weights=w) / before)
        stats[f"same_window{i}"] = np.mean(raw[pi] == raw)
    return out, p2, stats


def run():
    base.setup()
    previous = pd.read_csv(HERE.parent / "training.csv").set_index(["panel", "h", "seed"])
    keys = {(p, h, s) for p in base.TREE if p != "AICOS" for h in FOLDS for s in SEEDS}
    print(torch.__version__, torch.cuda.get_device_name(), "loading teacher scores", flush=True)
    source = {}
    for key, raw in archive("reviewer_views", ".npz", keys):
        with np.load(raw) as f:
            source[key] = f["ids"], f["q_syncE"]
    assert set(source) == keys
    rows = []
    with TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        for panel in base.TREE:
            print("Fitting", panel, flush=True)
            rows.extend(fit_panel(panel, source, Path(tmp), previous, HERE, labels))
            pd.DataFrame(rows).to_csv(HERE / "training.csv", index=False)
    torch.cuda.synchronize()
    assert not source and len(rows) == 96


if __name__ == "__main__":
    run()
