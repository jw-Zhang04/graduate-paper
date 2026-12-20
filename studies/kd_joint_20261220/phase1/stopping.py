"""Replay missing per-method stopping points and check each paired epoch-30 output."""
import argparse

import numpy as np
import pandas as pd

from inputs import HERE, load_data
from train import ARMS, SEEDS, init_workers, run, worker_args


def replay(ds):
    path = HERE / "results" / ds
    val = pd.read_csv(path/"inner.csv.gz")
    best = val.groupby(["h","arm","epoch"]).val_nll.mean().unstack().idxmin(axis=1).unstack()
    best = best[list(ARMS)]
    best.to_csv(path/"per_arm.csv")
    with np.load(path/"predictions.npz", allow_pickle=False) as saved:
        z, pick = saved["logits"], saved["epochs"]
        np.testing.assert_array_equal(saved["arms"], ARMS)
        np.testing.assert_array_equal(saved["seeds"], SEEDS)
    output = z[:, :, :, 0].copy()
    missing = []
    for h, row in best.iterrows():
        for j, arm in enumerate(ARMS):
            if row[arm] == 30:
                output[h, :, j] = z[h, :, j, 1]
            elif row[arm] != pick[h]:
                missing.append((h, j, int(row[arm])))
    print(ds, "models needing replay", len(missing)*len(SEEDS), flush=True)
    if missing:
        d, raw = load_data(ds)
        pd.testing.assert_frame_equal(d, pd.read_csv(path/"index.csv"))
        with np.load(path/"targets.npz", allow_pickle=False) as saved:
            hints = {(h,): saved[f"e_{h}"] for h in best.index}
        init_workers(*worker_args(d, raw, hints))
        for h, j, epoch in missing:
            for i, seed in enumerate(SEEDS):
                _, pred, _ = run(((h,), seed, epoch), (ARMS[j],))
                np.testing.assert_array_equal(pred[0][1], z[h,i,j,1])
                output[h,i,j] = pred[0][0]
            print("epoch 30 matched", h, ARMS[j], epoch, flush=True)
    np.savez_compressed(path/"per_arm.npz", logits=output, epochs=best.to_numpy(),
                        replayed=len(missing)*len(SEEDS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["USC","MOT"])
    replay(parser.parse_args().dataset)
