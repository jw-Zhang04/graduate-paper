"""Close the confidence x rival factorial design at fixed person-action means."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fit_joint import run, teacher_parts, projected, SOFT, SEEDS
from targets import balance_rivals, SMOOTH


def rename(frame, k, seed, h):
    # Same map across windows and both arms. Every rival receives another rival's value.
    perm = np.tile(np.arange(k), (len(frame), 1))
    offset = 6 * h + list(SEEDS).index(seed)
    for (u, y), ix in frame.groupby(["person", "y"]).indices.items():
        rng = np.random.default_rng([20261223, k, int(u), int(y)])
        cols = rng.permutation(np.delete(np.arange(k), y))
        perm[np.ix_(ix, cols)] = np.roll(cols, 1 + offset % (k - 2))
    fixed = perm == np.arange(k)
    assert np.array_equal(fixed, frame.y.to_numpy()[:, None] == np.arange(k))
    return perm


def labels(e, frame, w, seed, h):
    parts = teacher_parts(e, frame)
    one, r, _ = parts
    p2, _, ls, _ = projected(parts, frame, w)
    n, k = e.shape
    b = SMOOTH * (1 - 1/k) / SOFT
    soft = balance_rivals((1 - b) * one + b * r, frame, w)
    rival = (1 - SOFT) * one + SOFT * soft
    ix = np.arange(n), frame.y.to_numpy()
    np.testing.assert_allclose(rival[ix], ls[ix], rtol=0, atol=1e-12)
    perm = rename(frame, k, seed, h)
    group = frame.groupby(["person", "y"]).ngroup().to_numpy()
    sizes = np.bincount(group, w)
    stats = dict(rows=n, groups=len(sizes), mean_error=0.,
                 rms_to_ls=np.sqrt(np.average(((p2-ls)**2).sum(1),weights=w)))
    q = {"Rival": rival.astype("float32")}
    for key, x in [("RotR", rival), ("RotP", p2)]:
        renamed = np.take_along_axis(x, perm, axis=1)
        np.testing.assert_array_equal(renamed[ix], x[ix])
        np.testing.assert_array_equal(np.sort(renamed, axis=1), np.sort(x, axis=1))
        stats[key + "_tv"] = .5 * np.average(abs(x-renamed).sum(1), weights=w)
        q[key] = renamed.astype("float32")
    for v in q.values():
        assert v.min() > 0 and v[ix].min() >= .5
        np.testing.assert_allclose(v.sum(1, dtype=float), 1, atol=2e-7, rtol=0)
        err = max(abs(np.bincount(group, w * z)/sizes).max() for z in (v-ls).T)
        stats["mean_error"] = max(stats["mean_error"], err)
    assert stats["mean_error"] < 1e-7
    return q, p2, stats


if __name__ == "__main__":
    run(HERE, labels)
