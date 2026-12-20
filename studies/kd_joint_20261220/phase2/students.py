"""Keep the phase-one student and paired minibatches. Only the teacher targets change."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, repeat
from time import monotonic

from teacher import FIRST, HERE, load_data, name
from train import GRID, SEEDS, init_workers, run, worker_args

import numpy as np
import pandas as pd

ARMS = ("D", "H", "E")


def stops(val):
    v = val[val.arm.isin(ARMS)]
    common = v.groupby(["h","epoch"]).val_nll.mean().unstack().idxmin(axis=1)
    each = v.groupby(["h","arm","epoch"]).val_nll.mean().unstack().idxmin(axis=1).unstack()
    return each[list(ARMS)].assign(common=common)


def main(ds, workers):
    start = monotonic()
    dest = HERE/"results"/ds
    d, raw = load_data(ds)
    pd.testing.assert_frame_equal(d, pd.read_csv(FIRST/"results"/ds/"index.csv"))
    folds = range(d.fold.nunique())
    test = d.fold[d["eval"]].to_numpy()
    pairs = list(combinations(folds, 2))
    with np.load(dest/"teachers.npz") as data:
        hints = {s: data["e_"+name(s)] for s in [*combinations(folds,1), *pairs]}
    args = worker_args(d, raw, hints)
    with ProcessPoolExecutor(workers, initializer=init_workers, initargs=args) as pool:
        inner = [(s, seed, None) for s in pairs for seed in SEEDS]
        rows = []
        for n, (batch, _, _) in enumerate(pool.map(run, inner, repeat(ARMS)), 1):
            rows.extend(batch)
            if n % 12 == 0 or n == len(inner):
                print(ds, f"{monotonic()-start:.0f}s inner {n}/{len(inner)}", flush=True)
        cols = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows, columns=cols)
        assert len(val) == len(inner)*2*len(GRID)*len(ARMS) and (val.h != val.v).all()
        assert not val.duplicated(cols[:5]).any() and np.isfinite(val.iloc[:,5:]).all().all()
        val.to_csv(dest/"inner.csv.gz", index=False)
        pick = stops(val)
        pick.to_csv(dest/"selection.csv")
        print(ds, "validation selections\n", pick, flush=True)

        outer = [((h,), seed, int(pick.common[h])) for h in folds for seed in SEEDS]
        z = np.full((len(SEEDS),len(ARMS),3,len(test),d.y.nunique()), np.nan, dtype="float32")
        rows, replay = [], []
        # Store only the person-held-out predictions. Refit only for a missing separate stop.
        for job, (batch, pred, _) in zip(outer, pool.map(run, outer, repeat(ARMS)), strict=True):
            (h,), seed, ep = job
            rows.extend(batch)
            use = test == h
            out = z[SEEDS.index(seed)]
            out[:,:2,use,:] = np.asarray(pred)[:,:,use,:]
            for j, arm in enumerate(ARMS):
                own = int(pick.loc[h,arm])
                if own in (ep, GRID[-1]):
                    out[j,2,use] = out[j,int(own != ep),use]
                else:
                    replay.append((((h,),seed,own), (arm,)))
        if replay:
            for (job, (arm,)), (_, pred, _) in zip(replay, pool.map(run, *zip(*replay)), strict=True):
                (h,), seed, _ = job
                use = test == h
                out = z[SEEDS.index(seed),ARMS.index(arm)]
                np.testing.assert_array_equal(pred[0][1][use], out[1,use])
                out[2,use] = pred[0][0][use]
    fit = pd.DataFrame(rows, columns="h seed arm epoch train_f1 train_nll".split())
    assert len(fit) == len(outer)*len(ARMS)*len(GRID) and np.isfinite(z).all()
    fit.to_csv(dest/"fit.csv.gz", index=False)
    np.savez_compressed(dest/"predictions.npz", logits=z, arms=ARMS, seeds=SEEDS,
                        endpoints=["common","30","per_arm"], replayed=len(replay))
    print(ds, f"{monotonic()-start:.0f}s done", z.shape, "extra refits", len(replay), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["USC","MOT"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.dataset, args.workers)
