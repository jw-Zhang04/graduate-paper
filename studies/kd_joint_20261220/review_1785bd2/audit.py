"""Read the external archive as data only. Recompute F1, KL shares and replay mismatches."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import rel_entr

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PACKAGE = STUDY.parents[1]/"archives/IMU_KD_Replication_1785bd2/IMU_KD_Replication.zip"
SEEDS = (9101, 9102, 9103, 9201, 9202, 9203)
KEYS = ["view", "person", "fold", "seed", "arm"]


def geometry(train, prob):
    """Weighted conditional KL and RMS logit-gradient contrasts before batch averaging."""
    e = prob.astype(float)
    e /= e.sum(1, keepdims=True)
    w = 1/train.groupby(["person", "y"]).person.transform("size").to_numpy()
    idx = np.arange(len(e)), train.y.to_numpy()
    def gradient(t, alpha):
        q = e**(2/t)
        q /= q.sum(1, keepdims=True)
        q[idx] = 0
        shared = pd.DataFrame(q*w[:, None]).groupby(train.y).transform("sum").to_numpy()
        shared *= (q.sum(1)/shared.sum(1))[:, None]
        return alpha*t*(shared-q)

    high, low = gradient(2, .50), gradient(1, .25)
    def rms(x):
        return np.sqrt(np.average((x*x).sum(1), weights=w))
    energy = rms(high), rms(high/2), rms(low), rms(low)/rms(high)

    e[idx] = 0
    mass = e.sum(1)
    r = e/mass[:, None]
    avg = {}
    for name, group in [("H", []), ("G", ["fold"]), ("U", ["person"]), ("R", ["person", "trial"])]:
        if name == "R" and "trial" not in train:
            continue
        sums = pd.DataFrame(e*w[:, None]).groupby([train[col] for col in group+["y"]]).transform("sum").to_numpy()
        avg[name] = sums/sums.sum(1, keepdims=True)
    avg["E"] = r
    def gap(a, b):
        return np.average(mass*rel_entr(avg[a], avg[b]).sum(1), weights=w)
    ratios = {b+"-"+a: gap(b, a)/gap("E", "H") for a, b in zip(avg, list(avg)[1:])}
    np.testing.assert_allclose(sum(ratios.values()), 1, atol=1e-11, rtol=0)
    ratios["E-U"] = gap("E", "U")/gap("E", "H")
    return ratios, energy


def audit(z, ds, scores, shifts, shares, gradients):
    motion = ds == "M"
    archive = STUDY/"motion_kd/capacity/results"
    if not motion:
        archive /= "WISDM"
    index = STUDY/"base_ce/compact/results/MOT" if motion else archive
    source = STUDY/"motion_kd/results" if motion else archive
    root = "data/" if motion else "data/WISDM/"
    d = pd.read_csv(index/"index.csv.gz")
    pd.testing.assert_frame_equal(d, pd.read_csv(z.open(root+"index.csv.gz"), compression="gzip"))
    pd.testing.assert_frame_equal(pd.read_csv(archive/"steps.csv"), pd.read_csv(z.open(root+"steps.csv")))
    assert d.groupby("person").fold.nunique().eq(1).all()
    if motion:
        last = d.groupby(["person","y","trial"]).score.transform("any")
        d["view"] = np.select([d.score, ~last], ["index", "other"], default="excluded")
    else:
        d["view"] = "external"
    k = d.y.nunique()
    with np.load(source/"targets.npz") as local, np.load(BytesIO(z.read(root+"targets.npz"))) as cloud:
        assert set(local.files) == set(cloud.files)
        for name in local.files:
            np.testing.assert_array_equal(local[name], cloud[name])
        for h in range(4):
            train = d[d.fold != h].reset_index(drop=True)
            ratios, energy = geometry(train, local[f"E{h}"])
            gradients.append((ds, h, *energy))
            for pair, share in ratios.items():
                shares.append((ds, h, pair, share))

    for h, test in d.groupby("fold"):
        test = test.reset_index(drop=True)
        views = ["index", "other", "union"] if motion else ["external"]
        for seed in SEEDS:
            pred = {}
            for batch in ["runs", "temp", "reverse"]:
                with np.load(BytesIO(z.read(f"{batch}/{ds}_{h}_{seed}.npz"))) as saved:
                    for arm in saved.files:
                        x = saved[arm]
                        assert arm not in pred and x.shape == (len(test), k) and np.isfinite(x).all()
                        pred[arm] = x.argmax(1)
            assert len(pred) == (20 if motion else 19)
            with np.load(archive/f"fold{h}_{seed}/predictions.npz") as old:
                for arm in ["CE", "H50", "E50", "H25", "E25"]:
                    diff = pred[arm] != old["common_base_"+arm]
                    shifts.append((ds, h, seed, arm, len(test), int(diff.sum())))
            for view in views:
                part = test if view == "union" else test[test.view == view]
                for person, rows in part.groupby("person"):
                    truth = rows.y.to_numpy()
                    assert len(np.unique(truth)) == k
                    for arm, values in pred.items():
                        cm = np.bincount(k*truth+values[rows.index], minlength=k*k).reshape(k, k)
                        f1 = 200*(cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
                        scores.append((view, person, h, seed, arm, f1))


if __name__ == "__main__":
    scores, shifts, shares, gradients = [], [], [], []
    with ZipFile(PACKAGE) as z:
        for ds in ("M", "W"):
            audit(z, ds, scores, shifts, shares, gradients)
        f = pd.DataFrame(scores, columns=KEYS+["F1"])
        ref = pd.read_csv(z.open("tables/fresh_scores.csv"))
        pd.testing.assert_frame_equal(f.set_index(KEYS).sort_index(), ref.set_index(KEYS)[["F1"]].sort_index(),
                                      atol=1e-10, rtol=0, check_exact=False)
        mismatches = pd.DataFrame(shifts, columns="ds fold seed arm n disagree".split())
        keys = ["ds", "fold", "seed", "arm"]
        pd.testing.assert_frame_equal(mismatches.set_index(keys).sort_index(),
                                      pd.read_csv(z.open("tables/fresh_check.csv")).set_index(keys).sort_index())
        parts = pd.DataFrame(shares, columns="ds fold contrast share_KL".split())
        group = ["ds", "fold", "contrast"]
        reported = pd.read_csv(z.open("tables/geometry.csv")).groupby(group).share_KL.mean()
        values = parts.set_index(group).share_KL
        np.testing.assert_allclose(values, reported.loc[values.index], atol=1e-6, rtol=0)
    fits = f.assign(ds=np.where(f.view=="external","W","M")).groupby(["ds","fold","seed","arm"]).ngroups
    assert fits == 936
    print(fits, "cloud predictions,", len(f), "F1 rows validated")
    print(mismatches[["disagree", "n"]].sum())
    f.to_csv(HERE/"cloud_f1.csv.gz", index=False)
    mismatches.groupby(["ds","arm"])[["n","disagree"]].sum().to_csv(HERE/"disagreement.csv")
    parts.to_csv(HERE/"kl_shares.csv", index=False)
    pd.DataFrame(gradients, columns="ds fold T2_50 T2_25 T1_25 low_over_high".split()).to_csv(
        HERE/"gradient_rms.csv", index=False)
