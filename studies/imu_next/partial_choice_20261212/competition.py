"""Swap only competing training audio, with the query and true training anchor fixed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import fit
from bootstrap import score_weighted
from design import HERE, PRIVATE, METHODS, LEVELS, SEEDS, K, meta, macro, weights, save
from probability import OUT
from vote_sources import explain

FIELDS = ("truth", "center", "background", "other_people")
SOURCES = ("near", "far")


def assignments(dev):
    audio = fit.X[1, :, :, 66:118].astype(float)
    rows, batches = [], []
    for rotation, triplet in enumerate(fit.GROUPS[0]):
        a, b, c = triplet.T
        anchor = audio[a, 1]
        scale = np.std(anchor, axis=0)
        scale[scale == 0] = 1.

        def distance(x, y):
            return np.sqrt(np.mean(np.square((x-y)/scale), axis=-1))

        db, dc = (distance(anchor[:, None], audio[v]).min(axis=1) for v in (b, c))
        near, far = np.where(db <= dc, b, c), np.where(db <= dc, c, b)
        assert (near != far).all() and np.array_equal(np.sort(np.stack([near,far]),axis=0),
                                                       np.sort(np.stack([b,c]),axis=0))
        target = fit.EDGE[1, a, :, :, 66:118].astype(float)
        actual = distance(target, anchor[:, None, None])
        dn, df = (distance(target[:, :, :, None, :], audio[z, None, None, :, :]).min(axis=-1)
                  for z in (near, far))
        assert np.all(actual[:, -1] == 0)
        np.testing.assert_allclose(dn[:, -1, 0], np.minimum(db, dc))
        np.testing.assert_allclose(df[:, -1, 0], np.maximum(db, dc))
        for i, j, e in np.ndindex(actual.shape):
            rows.append((rotation, dev.record.iloc[a[i]], dev.person.iloc[a[i]],
                         dev.record.iloc[near[i]], dev.record.iloc[far[i]], LEVELS[j], 2*e,
                         db[i] == dc[i], actual[i,j,e], dn[i,j,e], df[i,j,e]))
        batches.append((a, b, c, near, far))
    tab = pd.DataFrame(rows, columns=["round","record","person","near_record","far_record","h","end",
                                      "anchor_tie","distance_to_anchor","near_distance","far_distance"])
    assert not tab.duplicated(["record","h","end"]).any() and tab.record.nunique() == len(dev)
    tab["M_near"] = tab.near_distance-tab.distance_to_anchor
    tab["M_far"] = tab.far_distance-tab.distance_to_anchor
    save(tab, "diagnostics/competitor_pairs.csv")
    return batches, tab


def train(cache, dev):
    fit.initialize(cache / PRIVATE, "inner")
    batches, exposure = assignments(dev)
    person = dev.person.to_numpy()
    hard = np.full((2, 2, 2, len(SEEDS), len(LEVELS), len(dev), 2), -1, np.int8)
    soft = np.zeros((len(SEEDS), 2, 2, len(dev), len(LEVELS), len(FIELDS)))
    max_err = 0
    for r, (a, b, c, near, far) in enumerate(batches):
        truth = np.repeat(fit.Y[a], 2*len(LEVELS))
        group = np.repeat(np.arange(len(a)), 2*len(LEVELS))
        for d, background in enumerate((b, c)):
            tr = np.column_stack([3*a+1, 3*background, 3*background+1, 3*background+2]).ravel()
            y = fit.Y[tr//3]
            np.testing.assert_array_equal(y, np.repeat(fit.Y[a],4))
            for u in range(2):
                base = fit.X[u].reshape(-1,119)[tr]
                test = fit.EDGE[u, a].reshape(-1,119)
                cases = []
                for donor in (near, far):
                    x = base.copy().reshape(len(a),4,119)
                    x[:, 1:, 66:118] = fit.X[u, donor, :, 66:118]
                    cases.append(x.reshape(-1,119))
                diff = cases[0] != cases[1]
                assert not diff[:, :66].any() and not diff[:,118].any() and not diff[::4].any()
                assert diff.any(axis=1).sum() == 3*len(a)
                for h, x in enumerate(cases):
                    for k, seed in enumerate(SEEDS):
                        model = fit.forest(seed, 1).fit(x, y)
                        s, pred, err, _, _ = explain(model, x, y, person[tr//3], test, truth, group)
                        max_err = max(max_err, err)
                        view = hard[d, h, u, k]
                        view[:, a] = pred.reshape(len(a), len(LEVELS), 2).swapaxes(0,1)
                        soft[k, h, u, a] += s[:, :4].reshape(len(a), len(LEVELS), 2, 4).mean(axis=2)/2
            print("Competing source", r+1, d+1, "of 3 by 2", flush=True)
    assert hard.min() >= 0 and max_err < 2e-12
    np.testing.assert_allclose(soft[...,0], soft[...,1:].sum(axis=-1), atol=1e-9)
    fit.persist(OUT/"competitor_predictions.npz", pred=hard, source=soft.astype(np.float32),
                methods=METHODS[:2], seeds=SEEDS, h=LEVELS, conditions=SOURCES,
                fields=FIELDS, largest_error=max_err)
    return hard, soft, exposure


def summarize(dev, hard, soft, exposure):
    people, w = weights(dev)
    pi = np.searchsorted(people, dev.person)
    y = dev.class_id.to_numpy()
    total = np.zeros((len(w),2,2,len(LEVELS),len(FIELDS)))
    avg = soft.mean(axis=0).transpose(2,0,1,3,4)
    for c in range(K):
        present = y == c
        wc = w[:, pi[present]].astype(float)
        result = wc @ avg[present].reshape(present.sum(), -1)
        total += (result/np.maximum(1, wc.sum(axis=1, keepdims=True))).reshape(total.shape)/K
    s = np.mean([soft[:, :, :, y == c].mean(axis=3) for c in range(K)], axis=0)
    val = hard.reshape(*hard.shape[:-2], -1)
    y2 = np.repeat(y,2)
    f1 = np.stack([macro(y2,p) for p in val]).mean(axis=0).transpose(2,0,1,3)
    weighted, _ = score_weighted(y2, np.repeat(pi,2), w.astype(np.float32), val)
    b = weighted.mean(axis=(1,4))  # draw, source, method, view
    b = np.concatenate([b[...,None], total],axis=-1)
    raw = np.concatenate([f1[...,None], s],axis=-1)
    pair = []
    for h, frame in exposure.groupby("h"):
        diff = frame.M_far-frame.M_near
        pair.append(dict(h=h, targets=len(frame), mean_d=frame.distance_to_anchor.mean(),
                         M_near=frame.M_near.mean(), M_far=frame.M_far.mean(), M_shift=diff.mean(),
                         larger=(diff>1e-10).sum(), smaller=(diff < -1e-10).sum(),
                         positive_M_near=(frame.M_near>0).sum(), positive_M_far=(frame.M_far>0).sum(),
                         anchor_ties=frame.anchor_tie.sum()))
    save(pd.DataFrame(pair),"diagnostics/competitor_distance.csv")

    rows = []
    for u, unit in enumerate((*METHODS[:2],"native_minus_g")):
        def select(z):
            return z[:,:,u] if u<2 else z[:,:,0]-z[:,:,1]
        unweighted, boot = select(raw), select(b)
        for j, h in enumerate((*LEVELS,"83minus0")):
            for m, field in enumerate(("macro_f1", *FIELDS)):
                def take(z):
                    return z[:,:,j,m] if j<len(LEVELS) else z[:,:,3,m]-z[:,:,0,m]
                x, z = take(unweighted), take(boot)
                delta = z[:,1]-z[:,0]
                paired = x[:,1]-x[:,0]
                rows.append(dict(method=unit, h=h, metric=field, near=x[:,0].mean(), far=x[:,1].mean(),
                                 far_minus_near=paired.mean(), p025=np.quantile(delta,.025),
                                 p975=np.quantile(delta,.975), positive=(paired>1e-10).sum(),
                                 negative=(paired < -1e-10).sum(), seeds=len(SEEDS)))
    save(pd.DataFrame(rows), "diagnostics/competitor_changes.csv")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    data=meta("dev")
    with threadpool_limits(limits=1):
        if args.replay:
            with np.load(OUT/"competitor_predictions.npz") as f:
                hard, soft = f["pred"], f["source"].astype(float)
            tab = pd.read_csv(OUT/"competitor_pairs.csv")
        else:
            hard, soft, tab = train(args.cache, data)
        summarize(data, hard, soft, tab)
