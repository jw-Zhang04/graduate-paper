"""Extend frozen paired trajectories once, preserving the original projected labels."""
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path.insert(0, str(P / "joint/use"))
from fit_use import rename, projected, teacher_parts
from fit_joint import base, ce, torch, streams, solve, appearances, FOLDS, SEEDS

POINTS = (25, 50, 75, 100, 150, 200)


def run(ds, source, temp):
    start = perf_counter()
    out, log = {}, []
    with np.load(P / f"{ds}.npz") as original, np.load(P / "joint/use" / f"{ds}.npz") as rotated:
        batches = base.aicos(temp) if ds == "AICOS" else base.batches(ds)
        for h, t, held, x, test in batches:
            assert set(t.person).isdisjoint(held.person)
            n = 600 if ds == "AICOS" else base.steps(ds, h)
            k = t.y.nunique()
            weights = ce.weights(t.person.values, t.y.values, k)
            fit = x.cuda()
            for seed in SEEDS:
                stem = f"fold{h}_{seed}"
                if ds == "AICOS":
                    with np.load(temp / "paired" / (stem + ".npz")) as saved:
                        ids, e = saved["ids"], saved["q_E"]
                else:
                    ids, e = source.pop((ds, h, seed))
                init, items, state = streams(x, h, seed, n, k)
                np.testing.assert_array_equal(ids, items[0].cpu().numpy().ravel())
                frame, _, _ = appearances(t, ids)
                w = weights[ids].reshape(n, -1)
                w = (w / w.sum(1, keepdims=True)).ravel()
                p2, c, ls, _ = projected(teacher_parts(e, frame), frame, w)
                rot = np.take_along_axis(p2, rename(frame, k, seed, h), axis=1)
                q = dict(P2=p2, C=c, RotP=rot, LS10=ls)
                order = np.random.default_rng([20261224, h, seed]).permutation(n)
                idx = np.r_[np.arange(n), order]
                schedule = [v[torch.as_tensor(idx, device="cuda")] for v in items]
                schedule[-1][n:] = 0.0003
                for arm, target in q.items():
                    q[arm] = target.reshape(n, -1, k)[idx].reshape(-1, k).astype("float32")

                def observe(pct, arm, net):
                    key = f"{stem}_{arm}"
                    z = base.predict(net, test)[:len(held)]
                    if pct == 100:
                        gold = rotated if arm == "RotP" else original
                        np.testing.assert_array_equal(z, gold[key], err_msg=ds + key)
                    else:
                        out[f"p{pct}_{key}"] = z.copy()
                    row = dict(ds=ds, fold=h, seed=seed, arm=arm, pct=pct, step=n*pct//100)
                    for name, table, scores in [("fit", t, base.predict(net, fit)), ("held", held, z)]:
                        hit = scores.argmax(1) == table.y.values
                        loss = np.logaddexp.reduce(scores.astype(float), axis=1) - scores[np.arange(len(table)), table.y]
                        means = pd.DataFrame(dict(hit=hit, loss=loss)).groupby(table.person.values).mean()
                        row[name + "_acc"] = means.hit.mean() * 100
                        row[name + "_nll"] = means.loss.mean()
                        row[name + "_people"] = len(means)
                    log.append(row)

                obs = {n*i//100: partial(observe, i) for i in POINTS}
                solve(x, t, test, h, seed, n*2, q, presentations=(init, schedule, state),
                      criterion=base.soft_ce, observers=obs)
                if seed == SEEDS[0]:
                    print(ds, h, seed, "four endpoints replayed", flush=True)
            print(ds, "fold", h, "seconds", round(perf_counter()-start, 1), flush=True)
    assert len(log) == 4 * 6 * len(POINTS) * 4
    np.savez_compressed(HERE / (ds + ".npz"), **out)
    pd.DataFrame(log).to_csv(HERE / (ds + ".csv"), index=False)


if __name__ == "__main__":
    base.setup()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    panels = sys.argv[1:] or ["KU", "MOT", "WISDM", "AICOS"]
    assert set(panels) <= set(base.TREE)
    keys = {(d, h, s) for d in panels if d != "AICOS" for h in FOLDS for s in SEEDS}
    source = {(d,h,s): (ids,e) for d,h,s,ids,e,_ in base.cells(keys)} if keys else {}
    assert set(source) == keys
    print("stream ready", len(keys), flush=True)
    with TemporaryDirectory() as temp, torch.cuda.stream(torch.cuda.Stream()):
        for ds in panels:
            run(ds, source, Path(temp))
    torch.cuda.synchronize()
    assert not source
