"""Complete the K/A/B/E factorial using the original CPU training routine."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"reliability"))
from fit import FIRST, OUT as REL, ce, pools
from runner_up import runner
from inputs import MOT

OUT = HERE/"results"
UP, WALK = 1, 2
assert MOT[UP][0] == "ups" and MOT[WALK][0] == "wlk"


def targets(train, e, h):
    y = train.y.to_numpy()
    k, _ = runner(train, e, h)
    pair = np.isin(y, (UP, WALK))
    a = np.where(pair[:, None], e, k)
    b = np.where(pair[:, None], k, e)
    np.testing.assert_array_equal(a.astype(float)+b, e.astype(float)+k)
    w = ce.weights(train.person.to_numpy(), y, 6)
    w /= w.sum()
    ok = e.argmax(1) == y
    rows = []
    arms = dict(K=k, A=a, B=b, E=e)
    for arm, v in arms.items():
        np.testing.assert_array_equal(v[~ok], e[~ok])
        np.testing.assert_array_equal(v[np.arange(len(y)), y], e[np.arange(len(y)), y])
        masked = np.eye(6, dtype=bool)[y]
        for_orig = np.where(masked, -1, e)
        for_new = np.where(masked, -1, v)
        np.testing.assert_array_equal(for_new == for_new.max(1, keepdims=True),
                                      for_orig == for_orig.max(1, keepdims=True))
        delta = v.astype(float)-k
        tv = np.abs(delta).sum(1)/2
        flips = ok & (v.argmax(1) != y)
        for c in range(6):
            use = y == c
            np.testing.assert_allclose(w[use] @ delta[use], 0, rtol=0, atol=1e-7)
            rows.append((h, arm, MOT[c][0], use.sum(), (use & ok).sum(), (use & (tv>0)).sum(),
                         w[use] @ tv[use], w[use & flips].sum(), w[use].sum()))
    return arms, rows


def train_job(job):
    h, seed, arm, step, path = job
    target = ce.train.tensors[4][arm+str(h)]
    rows, z = ce.job(("MOT", (h,), seed, "dense", step, step), soft=target, save_dir=path)
    assert np.isfinite(z[step]).all() and len(rows) == 1
    return h, seed, arm, step, *rows[0][4:]


def replay(h, step, path):
    import torch
    seed = ce.SEEDS[0]
    for arm, root in (("K", REL), ("E", FIRST)):
        train_job((h, seed, arm, step, path))
        name = f"{step}_fold{h}_{seed}.pt"
        old, new = [torch.load(p/name, map_location="cpu", weights_only=True) for p in (root/arm, path)]
        assert old["state"].keys() == new["state"].keys()
        assert all(torch.equal(t, new["state"][key]) for key, t in old["state"].items())


def main():
    start = monotonic()
    d, raw = pools.build("MOT", verify=True)
    d["eval"] = False
    steps = pd.read_csv(FIRST/"stops.csv", index_col="fold").CE.to_dict()
    assert steps == {0:400, 1:600, 2:350, 3:300}
    masks = dict(dense=np.ones(len(d), bool), score=d.score.to_numpy())
    for arm in ("A", "B"):
        (OUT/arm).mkdir(exist_ok=True, parents=True)
    jobs, ledger = [], []
    with np.load(FIRST/"targets.npz") as archive:
        for h, step in steps.items():
            train = d[d.fold != h]
            assert train.person.nunique() == 18 and set(train.person).isdisjoint(d[d.fold == h].person)
            arms, rows = targets(train, archive[f"E{h}"], h)
            ledger.extend(rows)
            for arm, v in arms.items():
                masks[arm+str(h)] = v
            jobs.extend((h, seed, arm, step, OUT/arm) for seed in ce.SEEDS for arm in ("A", "B"))
    pd.DataFrame(ledger, columns="fold arm source windows correct changed tv_from_K top_flip_weight weight".split()
                 ).to_csv(OUT/"targets.csv", index=False)
    records = []
    with ProcessPoolExecutor(8, initializer=ce.init_workers, initargs=ce.worker_args(d, raw, masks)) as pool:
        with TemporaryDirectory(dir=OUT) as tmp:
            pool.submit(replay, 3, steps[3], Path(tmp)).result()
        print("K and E states exact, fold 3 seed", ce.SEEDS[0], flush=True)
        for i, row in enumerate(pool.map(train_job, jobs), 1):
            records.append(row)
            if i%8 == 0:
                print("fits", i, "/", len(jobs), round(monotonic()-start), "s", flush=True)
    fit = pd.DataFrame(records, columns="fold seed arm step windows train_f1 train_nll".split())
    assert len(fit) == 48 and not fit.duplicated(["fold", "seed", "arm"]).any()
    fit.to_csv(OUT/"fit.csv", index=False)


if __name__ == "__main__":
    main()
