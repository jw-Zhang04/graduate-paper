"""Replay B and fit two time controls using only USC-HAD development recordings."""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLOUD = HERE / "cloud"
sys.path[:0] = [str(CLOUD), str(ROOT)]
import raw
from natural_teachers import ticket
from students import fit, M
from experiments.wrist_eligibility.evaluate import design

SOURCES = ("acc", "wide", "gyro200", "acc400")


def acceleration(x):
    rms = raw.features(x)
    rms /= np.sqrt((rms[:, :, :3] ** 2 + rms[:, :, 4:7] ** 2).mean(-1, keepdims=True))
    return np.stack([rms, raw.features(x - x.mean(2, keepdims=True))])


def inputs():
    with np.load(CLOUD / "teach.npz") as a:
        u, y, roles = a["u"], a["y"], a["roles"]
    segments = []
    with ZipFile(ROOT / "data/USC-HAD.zip") as archive:
        for person, activity in np.ndindex(14, 12):
            p, c = person + 1, activity + 1
            if (p, c) in {(14, 3), (3, 8), (5, 8)}:
                continue
            for t in (1, 2, 3):
                data = loadmat(BytesIO(archive.read(f"USC-HAD/Subject{p}/a{c}t{t}.mat")), squeeze_me=True)
                i = len(segments)
                assert (u[i], y[i]) == (person, activity)
                assert tuple(int(data[k]) for k in ("subject", "activity_number", "trial")) == (p, c, t)
                x = data["sensor_readings"]
                start = len(x) // 2 - 300
                segments.append(x[start:start + 600])
    x = np.stack(segments)
    assert x.shape == (495, 600, 6) and np.isfinite(x).all()
    short = x.reshape(495, 3, 200, 6)
    long = np.stack([x[:, i:i + 400] for i in (0, 100, 200)], axis=1)
    acc = acceleration(short[..., :3])
    for axis in range(3):
        np.testing.assert_array_equal(np.sort(roles[:, axis].ravel()), np.arange(495))
    for v in (u, y):
        assert not np.ptp(v[roles], axis=1).any()
    with np.load(CLOUD / "natural_targets.npz") as b:
        np.testing.assert_array_equal(acc[:, :, ::2], b["features"])
        np.testing.assert_array_equal([u, y], [b["u"], b["y"]])
    return u, y, roles, acc, raw.features(long[..., 3:]), raw.features(short[..., 3:]), acceleration(long[..., :3])


def setup(data):
    # The original teacher uses module globals initialized before Linux fork.
    global g400, g200, a400
    raw.U, raw.Y, raw.roles, raw.X, g400, g200, a400 = data


def fold(h):
    targets = np.empty((2, 4, 495, 2, 12), dtype=np.float32)
    for m in range(2):
        for j, extra in enumerate((None, g400, g200, a400[m])):
            raw.G = [None, extra]
            _, targets[m, j], _ = ticket((h, m, int(j != 0)))

    train = raw.U != h
    hard = np.eye(12)[raw.Y[train].repeat(2)]
    out = {}
    with threadpool_limits(limits=1):
        for sm, pre in enumerate(M):
            features = raw.X[sm, :, ::2].reshape(-1, 32).astype(float)
            rows = train.repeat(2)
            for arch in ("linear", "rbf"):
                x, z = design(features[rows], features[~rows], nonlinear=arch == "rbf")
                key = f"{arch}|{pre}|"
                out[key + "hard|-|-|1"] = fit(x, z, hard, None, 1)
                out[key + "ls|-|-|1"] = fit(x, z, .9 * hard + .1 / 12, None, 1)
                # fit averages hard and soft at T=1. Preserve hard-label class weights.
                out[key + "ls_fixed|-|-|1"] = fit(x, z, hard, .8 * hard + .2 / 12, 1)
                for m, teacher in enumerate(M):
                    for j, source in enumerate(SOURCES):
                        q = targets[m, j, train].reshape(-1, 12).astype(float)
                        q /= q.sum(1, keepdims=True)
                        for t in (1, 2):
                            out[key + f"{source}|{teacher}|{teacher}|{t}"] = fit(x, z, hard, q, t)
    return targets, out


if __name__ == "__main__":
    data = inputs()
    u, y = data[:2]
    teacher = np.empty((14, 2, 4, 495, 2, 12), np.float32)
    student = {}
    with ProcessPoolExecutor(6, initializer=setup, initargs=(data,)) as pool:
        for h, result in enumerate(pool.map(fold, range(14))):
            teacher[h], preds = result
            for name, p in preds.items():
                if name not in student:
                    student[name] = np.full((990, 12), np.nan, np.float32)
                student[name][(u == h).repeat(2)] = p
            print("Fold", h + 1, flush=True)
    p = np.stack(list(student.values()))
    assert len(student) == 76 and np.allclose(p.sum(-1), 1) and np.allclose(teacher.sum(-1), 1)
    with np.load(CLOUD / "natural_targets.npz") as a:
        diff = np.abs(teacher[:, :, :2] - a["p"])
        print("Max teacher probability change", diff.max(), "changed labels", np.count_nonzero(
            teacher[:, :, :2].argmax(-1) != a["p"].argmax(-1)))
    with np.load(CLOUD / "natural_predictions.npz") as b:
        ref = dict(zip(b["names"], b["p"]))
        keys = sorted(set(ref) & student.keys())
        assert len(keys) == 40
        old, new = (np.stack([s[k] for k in keys]) for s in (ref, student))
        print("Max student probability change", np.abs(old - new).max(),
              "changed labels", np.count_nonzero(old.argmax(-1) != new.argmax(-1)))
    held = teacher[u, :, :, np.arange(len(u))].transpose(1, 2, 0, 3, 4).reshape(2, 4, 990, 12)
    np.savez_compressed(HERE / "refit.npz", u=u.repeat(2), y=y.repeat(2), sources=SOURCES,
                        teacher=held, names=list(student), p=p)
