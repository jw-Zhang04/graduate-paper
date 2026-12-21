"""Exploratory follow-up. Restore the set of second-place actions on correct training targets."""
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

from fit import FIRST, OUT, ce, pools, targets, outer


def runner(fit, raw, fold):
    y = fit.y.to_numpy()
    w = ce.weights(fit.person.to_numpy(), y, 6)
    ok = raw.argmax(1) == y
    other = raw.astype(float)
    other[np.arange(len(y)), y] = 0
    mass = other.sum(1)
    top = other == other.max(1, keepdims=True)
    code = top @ (1 << np.arange(6))
    grouped = raw.copy()
    rows = []
    for c, key in np.unique(np.c_[y[ok], code[ok]], axis=0):
        use = ok & (y == c) & (code == key)
        total = w[use] @ other[use]
        relative = total/total.sum()
        v = mass[use, None]*relative
        v[:, c] = raw[use, c]
        grouped[use] = v
        np.testing.assert_allclose(np.average(grouped[use]-raw[use], weights=w[use], axis=0),
                                   0, atol=1e-7, rtol=0)
        labels = "+".join(map(str, np.where(top[use][0])[0]))
        rows.append((fold, c, key, labels, use.sum(), w[use].sum()/w.sum(),
                     w[use] @ mass[use]/w.sum()))
    np.testing.assert_array_equal(grouped[~ok], raw[~ok])
    np.testing.assert_array_equal(grouped[np.arange(len(y)), y], raw[np.arange(len(y)), y])
    np.testing.assert_allclose(grouped.sum(1), 1., rtol=0, atol=3e-7)
    assert grouped.min() > 0
    return grouped, rows


def verify_r(path, step):
    seed = ce.SEEDS[0]
    _, pred = ce.job(("MOT", (0,), seed, "dense", step, step),
                     soft=ce.train.tensors[4]["R0"], save_dir=Path(path))
    from model import load
    net, info = load(OUT/"R"/f"{step}_fold0_{seed}.pt")
    x, _, _, fold, masks, _ = ce.train.tensors
    assert info["held"] == [0]
    np.testing.assert_array_equal(pred[step], net(x[(fold == 0) & masks["score"]]).detach().numpy())


def main():
    d, raw = pools.build("MOT", verify=True)
    d["eval"] = False
    steps = pd.read_csv(FIRST/"stops.csv", index_col="fold").CE.to_dict()
    masks = dict(dense=np.ones(len(d), bool), score=d.score.to_numpy())
    (OUT/"K").mkdir(exist_ok=True)
    ledger = []
    with np.load(FIRST/"targets.npz") as teacher:
        for h in steps:
            train = d[d.fold != h]
            masks[f"K{h}"], rows = runner(train, teacher[f"E{h}"], h)
            ledger.extend(rows)
        masks["R0"] = targets(d[d.fold != 0], teacher["E0"], 0)[0]["R"]
    pd.DataFrame(ledger, columns="fold y code runner windows weight mass".split()).to_csv(
        OUT/"runner_groups.csv", index=False)
    jobs = [(h, s, "K", t, 0.) for h, t in steps.items() for s in ce.SEEDS]
    with ProcessPoolExecutor(8, initializer=ce.init_workers, initargs=ce.worker_args(d, raw, masks)) as pool:
        with TemporaryDirectory(dir=OUT) as path:
            pool.submit(verify_r, path, steps[0]).result()
        print("R replay exact", flush=True)
        records = list(pool.map(outer, jobs))
    pd.DataFrame(records, columns="fold seed arm step eps windows train_f1 train_nll".split()).to_csv(
        OUT/"runner_fit.csv", index=False)
    print("K fits", len(records), flush=True)


if __name__ == "__main__":
    main()
