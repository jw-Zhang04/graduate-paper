"""Paired training intervention. Only the training windows and their cross-fitted scores set targets."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import OUT as FIRST, FOLDS, ce, pools

OUT = HERE / "results"
ARMS = ("G", "W", "R", "Wm", "Rm")


def targets(fit, raw, fold):
    e = raw.astype(float)
    y = fit.y.to_numpy()
    w = ce.weights(fit.person.to_numpy(), y, 6)
    wrong = e.argmax(1) != y
    idx = np.arange(len(y)), y
    assert (e == e.max(1, keepdims=True)).sum() == len(y)
    other = e.copy()
    other[idx] = 0
    mass = other.sum(1)
    out = {a: e.copy() for a in ARMS}
    rows = []
    for c in range(6):
        take = y == c
        groups = {"W": take & wrong, "R": take & ~wrong}
        change = {}
        for arm, g in groups.items():
            total = w[g] @ other[g]
            assert total.sum() > 0
            shared = mass[g, None] * (total / total.sum())
            shared[:, c] = e[g, c]
            if g.sum() == 1:
                shared = e[g]
            out["G"][g] = out[arm][g] = shared
            change[arm] = w[g] @ np.abs(shared-e[g]).sum(1) / 2
        budget = min(change.values())
        for arm, g in groups.items():
            fraction = budget/change[arm] if change[arm] else 1.
            out[arm+"m"][g] = e[g] + fraction*(out[arm][g] - e[g])
            rows.append((fold, c, arm, g.sum(), w[g].sum()/w[take].sum(),
                         change[arm]/w[take].sum(), budget/w[take].sum(), fraction))
    out = {a: v.astype("float32") for a, v in out.items()}
    # Check the actual float32 targets used by the training loop.
    for arm, v in out.items():
        assert v.min() > 0
        np.testing.assert_array_equal(v[idx], raw[idx])
        np.testing.assert_allclose(v.sum(1), 1., atol=3e-7, rtol=0)
        if arm != "G":
            keep = ~wrong if arm.startswith("W") else wrong
            np.testing.assert_array_equal(v[keep], raw[keep])
    for c in range(6):
        take = y == c
        for g in (take & wrong, take & ~wrong):
            for v in out.values():
                np.testing.assert_allclose(np.average(v[g]-e[g], weights=w[g], axis=0),
                                           0, atol=1e-7, rtol=0)
        tv = [np.average(abs(out[arm][take]-e[take]).sum(1)/2, weights=w[take])
              for arm in ("Wm", "Rm")]
        np.testing.assert_allclose(*tv, atol=1e-7, rtol=0)
    return out, rows


def inner(args):
    held, seed, eps = args
    rows, _ = ce.job(("MOT", held, seed, "dense", None, None), label_smoothing=eps)
    return [(h, v, seed, step, f1, nll, eps) for h, v, _, _, step, f1, nll in rows]


def outer(args):
    h, seed, arm, step, eps = args
    soft = None if arm == "LS" else ce.train.tensors[4][arm+str(h)]
    rows, z = ce.job(("MOT", (h,), seed, "dense", step, step), soft=soft,
                     save_dir=OUT/arm, label_smoothing=eps)
    _, _, _, _, n, f, l = rows[0]
    assert np.isfinite(z[step]).all()
    return h, seed, arm, step, eps, n, f, l


def replay(path):
    h, seed = 0, ce.SEEDS[0]
    step = int(pd.read_csv(FIRST/"stops.csv", index_col="fold").at[h, "CE"])
    with np.load(FIRST/"logits.npz") as old:
        for arm in ("CE", "E"):
            soft = None if arm == "CE" else ce.train.tensors[4]["E0"]
            _, z = ce.job(("MOT", (h,), seed, "dense", step, step), soft=soft, save_dir=Path(path))
            np.testing.assert_array_equal(z[step], old[f"{h}_{seed}_{arm}_{step}"])


def main():
    start = monotonic()
    d, x = pools.build("MOT", verify=True)
    d["eval"] = False
    steps = pd.read_csv(FIRST/"stops.csv", index_col="fold").CE.to_dict()
    masks = dict(dense=np.ones(len(d), bool), score=d.score.to_numpy())
    ledger, jobs, routing = [], [], []
    for arm in (*ARMS, "LS"):
        (OUT/arm).mkdir(exist_ok=True, parents=True)
    with np.load(FIRST/"targets.npz") as teacher:
        masks["E0"] = teacher["E0"]
        for h in FOLDS:
            train = d[d.fold != h]
            assert train.person.nunique() == 18 and set(train.person).isdisjoint(d[d.fold == h].person)
            v, rows = targets(train, teacher[f"E{h}"], h)
            ledger.extend(rows)
            for arm in ARMS:
                alias = arm[0] if arm.endswith("m") and np.array_equal(v[arm], v[arm[0]]) else arm
                routing.append((h, arm, alias, steps[h]))
                if alias == arm:
                    masks[arm+str(h)] = v[arm]
                    jobs.extend((h, s, arm, steps[h], 0.) for s in ce.SEEDS)
    pd.DataFrame(ledger, columns="fold y arm windows weight tv matched_tv fraction".split()).to_csv(
        OUT/"targets.csv", index=False)
    args = ce.worker_args(d, x, masks)
    fits = []
    with ProcessPoolExecutor(8, initializer=ce.init_workers, initargs=args) as pool:
        with TemporaryDirectory(dir=OUT) as path:
            pool.submit(replay, path).result()
        print("original CE and E exactly replayed", flush=True)
        grid = [(held, s, eps) for held in combinations(FOLDS, 2)
                for s in ce.INNER for eps in (.05, .1, .2)]
        validation = []
        for i, records in enumerate(pool.map(inner, grid), 1):
            validation.extend(records)
            if i % 12 == 0:
                print("LS inner", i, round(monotonic()-start), flush=True)
        val = pd.DataFrame(validation, columns="h v seed step f1 nll eps".split())
        prior = pd.read_csv(FIRST/"inner.csv.gz").query("arm == 'CE'").drop(columns="arm")
        val = pd.concat([val, prior.assign(eps=0.)], ignore_index=True)
        val = val[val.step == val.h.map(steps)]
        assert (val.h != val.v).all() and not val.duplicated(["h", "v", "seed", "eps"]).any()
        assert len(val) == 4*3*2*4
        val.to_csv(OUT/"ls_inner.csv", index=False)
        best = val.groupby(["h", "eps"]).f1.mean().unstack().idxmax(axis=1)
        for h, eps in best.items():
            routing.append((h, "LS", "LS" if eps else "CE", steps[h]))
            if eps:
                jobs.extend((h, s, "LS", steps[h], eps) for s in ce.SEEDS)
        print("LS choices", best.to_dict(), "new fits", len(jobs), flush=True)
        pd.DataFrame(routing, columns=["fold", "arm", "source", "step"]).to_csv(OUT/"routes.csv", index=False)
        for i, result in enumerate(pool.map(outer, jobs), 1):
            fits.append(result)
            if i % 12 == 0:
                print("trained", i, "of", len(jobs), round(monotonic()-start), flush=True)
    pd.DataFrame(fits, columns="fold seed arm step eps windows train_f1 train_nll".split()).to_csv(
        OUT/"fit.csv", index=False)
    print("complete", len(fits), round(monotonic()-start), flush=True)


if __name__ == "__main__":
    main()
