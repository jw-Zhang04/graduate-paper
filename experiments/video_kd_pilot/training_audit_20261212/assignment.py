"""Complete the paired teacher-assignment comparison on F–J only."""
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import torch

from batch_checks import check, draw
from collect import score_stage
from partitions import SEEDS
from pro_controls import read
from regroup import OUT, SCHEMES
from source_audit import DATA
from students import configure, fit, fold_data, Model


def class_average(y, q):
    p = np.empty_like(q)
    for label in (0, 1):
        ix = y == label
        p[ix] = (q[ix].sum(0) - q[ix]) / (ix.sum() - 1)
    return p


def redraw(s, f, seed, y):
    rng = np.random.default_rng([1121220, SCHEMES.index(s), f, seed])
    donor = np.empty(len(y), dtype=int)
    for label in (0, 1):
        order = rng.permutation(np.flatnonzero(y == label))
        donor[order] = np.roll(order, 1)
    np.testing.assert_array_equal(np.sort(donor), np.arange(len(y)))
    np.testing.assert_array_equal(y[donor], y)
    assert (donor != np.arange(len(y))).all()
    return donor


def train(stage):
    configure()
    d, table, hints = read(OUT)
    pixels = np.load(DATA/"rlvs_full_rgb.npy", mmap_mode="r")
    model = Model(8).to(device="cuda", memory_format=torch.channels_last_3d)
    plan = pd.read_csv(OUT/"pro_targets.csv.gz")
    runs, checks, maps = [], [], []
    for s in SCHEMES:
        for f in range(4):
            data = fold_data(d, table, hints, pixels, s, f)
            tr, va = data["tr"], data["va"]
            h = hints[(hints.scheme == s) & (hints.fold == f) & ~hints.inner]
            split = plan[(plan.scheme == s) & (plan.fold == f)]
            np.testing.assert_array_equal(split.row, tr)
            y = d.label.to_numpy()[tr]
            q = expit(h[["raw","flip"]].to_numpy()/2)
            probs = {"kd": q}
            if stage == "classmean":
                z = torch.tensor(logit(class_average(y, q)), device="cuda", dtype=torch.float32)
                data["hints"]["classmean"] = torch.stack([-z, z], dim=-1)
                tags = y
                seeds, arms = SEEDS, ("classmean",)
            else:
                tags = 2*y + split.tier.to_numpy()
                seeds, arms = SEEDS[6:], ("mean", "redraw")
            # Independent check by explicitly enumerating donors, including both views.
            ix = np.arange(len(tr))
            p = np.stack([q[(tags == t) & (ix != i)].mean(0) for i, t in enumerate(tags)])
            probs[arms[0]] = p
            for seed in seeds:
                if stage == "fresh":
                    ids = redraw(s, f, seed, y)
                    data["hints"]["redraw"] = data["hints"]["kd"][torch.from_numpy(ids).cuda()]
                    probs["redraw"] = q[ids]
                    maps.append(pd.DataFrame(dict(scheme=s, fold=f, seed=seed, row=tr, donor=tr[ids])))
                idx, flips = draw(seed, len(tr))
                frames = pixels[d["index"].to_numpy()[tr[idx]]]
                frames[flips] = frames[flips,:,:,::-1,:]
                batch = torch.from_numpy(frames).cuda()
                for arm in arms:
                    actual = data["hints"][arm]
                    np.testing.assert_allclose(torch.softmax(actual/2, -1)[...,1].cpu(), probs[arm],
                                               rtol=0, atol=2e-7)
                    record = fit(stage, s, f, seed, arm, seed, data)
                    rec = SimpleNamespace(**record["config"])
                    checks.append(check(model, rec, batch, y[idx], probs, idx, flips, tr, va))
                    runs.append({**record["config"], "seconds": record["seconds"]})
            print(stage, s, f, len(runs), "of 240", flush=True)
    assert len(runs) == len(checks) == 240
    if maps:
        pd.concat(maps).to_csv(OUT/"fresh_donors.csv.gz", index=False)
    pd.DataFrame(checks).to_csv(OUT/f"checks_{stage}.csv", index=False)
    pd.DataFrame(runs).to_csv(OUT/f"runs_{stage}.csv", index=False)
    score_stage(stage, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("classmean", "fresh"))
    train(parser.parse_args().stage)
