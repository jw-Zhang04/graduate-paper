"""Three training-class switches at a time. No fitting on outer users."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
PAIR = P / "pairing"
sys.path[:0] = [str(PAIR / "sensors"), str(P / "joint")]
from fit_acc import batches, teachers, scores, transformed
from fit_pairing import labels, archive, base, SEEDS, FOLDS, torch, projected, teacher_parts
from allocation import streams, solve, appearances, ce, total


def data(panel):
    keys = {(panel, h, s) for h in FOLDS for s in SEEDS}
    src = {}
    for key, blob in archive("reviewer_views", ".npz", keys):
        with np.load(blob) as f:
            src[key] = f["ids"], f["q_syncE"]
    assert set(src) == keys
    return src


def run(ds, refine=False):
    tic = perf_counter()
    src = data(ds)
    saved, rows, diag = {}, [], []
    energy = []
    ku = ds == "KU"
    path = PAIR / "sensors" if ku else PAIR
    with TemporaryDirectory() as tmp, np.load(P / f"{ds}.npz") as high, np.load(path / f"{ds}.npz") as low:
        for h, t, held, x, test, raw in batches(ds, Path(tmp)):
            assert set(t.person).isdisjoint(held.person)
            if ku:
                models = teachers(t, raw, h)
            n = base.steps(ds, h)
            k = t.y.nunique()
            wt = ce.weights(t.person.values, t.y.values, k)
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                sched = streams(x, h, seed, n, k)
                ids, e6 = src.pop((ds, h, seed))
                np.testing.assert_array_equal(ids, sched[1][0].cpu().numpy().ravel())
                frame, g, _ = appearances(t, ids)
                w = wt[ids].reshape(n, -1)
                w = (w / w.sum(1, keepdims=True)).ravel()
                y = frame.y.to_numpy()
                if ku:
                    _, six, _ = transformed(raw, h, seed, sched)
                    X = ce.train.teacher_features(six)
                    del six
                    e3 = scores(models, X, frame, 32)
                    a, _, ls, _ = projected(teacher_parts(e6, frame), frame, w)
                    b, _, _, _ = projected(teacher_parts(e3, frame), frame, w)
                    controls = {"orig": b.astype("float32")}
                    bit = np.where(y == 3, 1, np.where(y == 4, 2, 4))
                    # Diagnostics only. Both teachers exclude the person and the outer fold.
                    for ch, e, q in [(3, e3, b), (6, e6, a)]:
                        arg = e.argmax(1)
                        for (person, c), ix in frame.groupby(["person", "y"]).indices.items():
                            prob = np.bincount(arg[ix], minlength=k) / len(ix)
                            rms = np.sqrt(np.average((q[ix] - ls[ix]) ** 2, axis=0, weights=w[ix]))
                            for j in range(k):
                                diag.append((h, seed, person, c, ch, j, 100 * prob[j], rms[j]))
                else:
                    controls, a, _ = labels(e6, frame, w, seed, h)
                    ls = 0.9 * np.eye(k)[y] + 0.1 / k
                    bit = np.where(y == 2, 1, np.where(y < 2, 2, 4))
                q = {"P2": a.astype("float32"), **controls}
                if refine:
                    # Split only the rest block internally, leaving the other two intact.
                    bit = np.where((bit == 4) & (y >= 4), 8, bit)
                for name, b in controls.items():
                    if refine:
                        change = w * ((q["P2"].astype(float) - b) ** 2).sum(1)
                        for key in (1, 2, 4, 8):
                            diag_tag = (
                                ds,
                                h,
                                seed,
                                name,
                                key,
                                w[bit == key].sum() / w.sum(),
                                change[bit == key].sum() / change.sum(),
                                change[bit == key].sum() / w[bit == key].sum(),
                            )
                            energy.append(diag_tag)
                    for mask in range(4, 12) if refine else range(1, 7):
                        q[f"{name}_{mask}"] = np.where((bit & mask)[:, None] != 0, q["P2"], b)
                # Whole group rows are interchanged. Check the two endpoints of each path.
                err = max(
                    abs(total(q[name] - ls, g, w) / np.bincount(g, w)[:, None]).max()
                    for name in ["P2", *controls]
                )
                assert err < 1e-7 and np.all(np.bincount(bit)[[1, 2, 4]] > 0)
                _, pred, _, audit = solve(
                    x,
                    t,
                    test,
                    h,
                    seed,
                    n,
                    q,
                    h == 0 and seed == SEEDS[0],
                    presentations=sched,
                    criterion=base.soft_ce,
                )
                np.testing.assert_array_equal(pred.pop("P2")[: len(held)], high[stem + "P2"])
                for key in controls:
                    np.testing.assert_array_equal(pred.pop(key)[: len(held)], low[stem + key])
                for name, z in pred.items():
                    saved[stem + name] = (
                        z[: len(held)].argmax(1).astype("uint8") if refine else z[: len(held)]
                    )
                rows.append(
                    (ds, h, seed, n, len(pred), len(controls) + 1, err, audit.get("matches_eager", False))
                )
            print(ds, "sources fold", h, round(perf_counter() - tic, 1), flush=True)
    assert len(rows) == 24 and not src and rows[0][-1]
    np.savez_compressed(HERE / "sources" / (ds + ("_refined" if refine else "") + ".npz"), **saved)
    if refine:
        pd.DataFrame(energy, columns="panel h seed control bit mass fraction mean_square".split()).to_csv(
            HERE / "sources" / f"{ds}_energy.csv", index=False
        )
    if ku and not refine:
        df = pd.DataFrame(diag, columns="h seed person y axes predicted rate rms".split())
        df.groupby(["y", "predicted", "axes"])[["rate", "rms"]].mean().to_csv(
            HERE / "sources" / "teacher.csv"
        )
    return rows


if __name__ == "__main__":
    base.setup()
    (HERE / "sources").mkdir(exist_ok=True)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    log = []
    refine = "--refine" in sys.argv
    logfile = "refined_training.csv" if refine else "training.csv"
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in ("KU", "MOT"):
            log.extend(run(ds, refine))
            pd.DataFrame(log, columns="panel h seed steps new replayed mean_error eager".split()).to_csv(
                HERE / "sources" / logfile, index=False
            )
    torch.cuda.synchronize()
