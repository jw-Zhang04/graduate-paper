"""Equal exposure per pair, with disjoint seeds for assigning exposure and scoring it."""
import argparse
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from bootstrap import score_weighted
from design import K, SEEDS, PRIVATE, METHODS, meta, macro, weights, save
import fit
from probability import OUT

NAME = OUT / "allocation_predictions.npz"


def train(cache, dev):
    fit.initialize(cache / PRIVATE, "inner")
    triples = fit.GROUPS[0]
    n = len(triples[0])
    ids = triples[:, :, :2]
    assert np.all(np.bincount(ids.ravel()) == 2)
    assert np.all(fit.Y[triples] == fit.Y[triples[:, :, :1]])
    assert np.all(dev.person.to_numpy()[triples] == dev.person.to_numpy()[triples[:, :, :1]])
    distance = np.empty(ids.shape)
    # trees, center present/absent, unit, rotation, seed, 0/83, pair, member, end
    pred = np.full((2, 2, 2, 3, len(SEEDS), 2, n, 2, 2), -1, np.int8)
    for r, group in enumerate(triples):
        pair, back = group[:, :2], group[:, 2]
        middle = 3*pair + 1
        base = 3*back[:, None] + np.arange(3)
        train_all = np.column_stack((middle, base)).ravel()
        audio = fit.X[0, :, :, 66:118].astype(float)
        scale = audio.reshape(-1, 52)[train_all].std(axis=0)
        scale[scale == 0] = 1
        diff = audio[pair][:, :, [0, 2]] - audio[pair][:, :, 1:2]
        distance[r] = np.sqrt(np.mean((diff/scale)**2, axis=-1)).mean(axis=-1)
        targets = (3*pair[:, :, None]+[0, 2]).ravel()
        for j, rows in enumerate((train_all, base.ravel())):
            assert len(np.unique(rows)) == n*(5-2*j) and not np.intersect1d(rows, targets).size
            assert np.isin(pair, rows//3).all() if j == 0 else not np.isin(pair, rows//3).any()
            y = fit.Y[rows//3]
            for u in range(2):
                x = fit.X[u].reshape(-1, 119)[rows]
                e = fit.EDGE[u, pair][:, :, [0, 3]].transpose(2, 0, 1, 3, 4)
                np.testing.assert_array_equal(e[0].reshape(-1,119), fit.X[u].reshape(-1,119)[targets])
                np.testing.assert_array_equal(e[0, ..., :66], e[1, ..., :66])
                np.testing.assert_array_equal(e[0, ..., 118], e[1, ..., 118])
                for k, seed in enumerate(SEEDS):
                    forest = fit.forest(seed, 1).fit(x, y)
                    small = copy(forest)
                    small.estimators_, small.n_estimators = forest.estimators_[:8], 8
                    for t, model in enumerate((forest, small)):
                        pred[t, j, u, r, k] = model.predict(e.reshape(-1, 119)).reshape(2, n, 2, 2)
            print("Pair allocation", r+1, j+1, "of 3 x 2", flush=True)
    assert pred.min() >= 0
    fit.persist(NAME, pred=pred, ids=ids, distance=distance, methods=METHODS[:2],
                seeds=SEEDS, trees=[128,8], views=[0,83], training=["with_center","without_center"])


def assign(measures):
    # rotation, group, member
    tie = measures[..., 0] == measures[..., 1]
    r, i = np.indices(tie.shape)
    first = np.where(tie, (r+i)%2 == 0, measures[..., 0] > measures[..., 1])
    return first, tie


def crossfit(low, split):
    # low = method, rotation, seed, group, member, edge. Never read h=83 here.
    selected = np.empty(low.shape[1:4], bool)
    ties = np.zeros_like(selected)
    tie_count = 0
    for half in (0, 1):
        source, target = np.flatnonzero(split != half), np.flatnonzero(split == half)
        p = np.take(low, source, axis=2)
        assert len(source) == len(target) == 20 and not np.intersect1d(source,target).size
        votes = sum(np.square((p == c).sum(axis=2)) for c in range(K))
        a, tie = assign((votes[1]-votes[0]).sum(axis=-1))
        selected[:, target] = a[:, None]
        ties[:, target] = tie[:, None]
        tie_count += tie.sum()
    return selected, ties, tie_count


def evaluate(p, mask, y, pi, w=None, detail=False):
    # p = source, unit, rotation, seed, view, group, member, edge
    first = np.stack((mask, ~mask), axis=-1)[..., None]
    assert np.all(first.sum(axis=-2) == 1)
    low, high = p[:, :, :, :, 0], p[:, :, :, :, 1]
    z = np.stack([np.where(first, high, low), np.where(first, low, high)])
    # direction, source, unit, rotation, seed, target
    a = z.reshape(*z.shape[:5], -1)
    if w is None:
        result = macro(y, a)[None]
    else:
        result, _ = score_weighted(y, pi, w, a)
        np.testing.assert_allclose(result[0], macro(y, a), atol=1e-9)
        for d, j, u in np.ndindex(2, 2, 2):
            test = f1_score(y, a[d,j,u,1,0], labels=np.arange(K), average="macro",
                            sample_weight=w[1,pi], zero_division=0)
            np.testing.assert_allclose(result[1,d,j,u,1,0], 100*test, atol=1e-9)
    g = (result[:,:,:,0]-result[:,:,:,1]).mean(axis=(-1,-2))
    delta = g[:,0]-g[:,1]
    both = np.column_stack((delta, delta[:,0]-delta[:,1]))
    if not detail:
        return both[0]
    ok = 100*(a == y)
    gap = (ok[:,:,0]-ok[:,:,1]).mean(axis=(2,3))
    move = gap[0]-gap[1]
    person = np.stack([move[:, pi == i].mean(axis=1) for i in range(pi.max()+1)])
    return g, both, np.column_stack((person, person[:,0]-person[:,1]))


def summarize(dev):
    people, b = weights(dev)
    w = np.vstack([np.ones(len(people)), b]).astype(np.float32)
    with np.load(NAME) as data:
        pred, ids, distance = data["pred"], data["ids"], data["distance"]
        np.testing.assert_array_equal(data["seeds"], SEEDS)
    who = dev.person.to_numpy()[ids]
    truth = dev.class_id.to_numpy()[ids]
    assert (truth == truth[0]).all() and (who == who[0]).all()
    y = np.repeat(truth[0].ravel(), 2)
    pi = np.repeat(np.searchsorted(people, who[0].ravel()), 2)
    seeds = np.arange(len(SEEDS))
    splits = [seeds//20, seeds%2] + [np.random.default_rng(k).permutation(seeds)//20 for k in range(502,552)]
    direct, tied = assign(distance)
    names = ("with_center", "without_center", "excess")
    rows, sens, individual, sims, endpoints = [], [], [], [], []
    for t, trees in enumerate((128,8)):
        p = pred[t]
        low = p[0,:,:,:,0]
        for rule in ("distance", "stability"):
            if rule == "distance":
                mask, ties = (np.repeat(v[:,None,:],len(SEEDS),axis=1) for v in (direct,tied))
                count, pairs = tied.sum(), tied.size
            else:
                mask, ties, count = crossfit(low, splits[0])
                pairs = 2*tied.size
            g_all, delta, per_person = evaluate(p,mask,y,pi,w,True)
            g = g_all[0]
            for j, label in enumerate(names[:2]):
                pos, neg = g_all[1:,0,j], g_all[1:,1,j]
                endpoints.append(dict(trees=trees,rule=rule,comparison=label,
                                      direct=g[0,j],reverse=g[1,j],
                                      direct_p025=np.quantile(pos,.025),direct_p975=np.quantile(pos,.975),
                                      reverse_p025=np.quantile(neg,.025),reverse_p975=np.quantile(neg,.975),
                                      positive_to_negative=((pos>1e-10)&(neg<-1e-10)).sum(),
                                      negative_to_positive=((neg>1e-10)&(pos<-1e-10)).sum(),
                                      draws=len(pos)))
            flipped = evaluate(p,mask^ties,y,pi)
            for j,label in enumerate(names):
                z = per_person[:,j]
                if j in (0,2):
                    sims.append((len(rows),delta[:,j]))
                rows.append(dict(trees=trees, rule=rule, comparison=label, ties=count, decisions=pairs,
                                 direct=g[0,j] if j < 2 else np.nan, reverse=g[1,j] if j < 2 else np.nan,
                                 change=delta[0,j], opposite_ties=flipped[j],
                                 p025=np.quantile(delta[1:,j],.025), p975=np.quantile(delta[1:,j],.975),
                                 positive_people=(z>1e-10).sum(), negative_people=(z<-1e-10).sum()))
                individual.extend((trees,rule,label,who,x) for who,x in zip(people,z))
        for split_id, split in enumerate(splits):
            mask, ties, count = crossfit(low, split)
            base = evaluate(p,mask,y,pi)
            alt = evaluate(p,mask^ties,y,pi)
            if split_id == 0:
                np.testing.assert_allclose(base,delta[0])
                np.testing.assert_allclose(alt,flipped)
            sens.extend((trees,split_id,n,count,x,a) for n,x,a in zip(names,base,alt))
    assert len(sims) == 8
    estimates = np.stack([v for _,v in sims],axis=1)
    sd = estimates[1:].std(axis=0,ddof=1)
    critical = np.quantile(np.max(abs(estimates[1:]-estimates[0])/sd,axis=1),.95)
    for (ix,z),err in zip(sims,sd):
        rows[ix].update(sim_lo=z[0]-critical*err, sim_hi=z[0]+critical*err)
    save(pd.DataFrame(rows),"diagnostics/allocation.csv")
    save(pd.DataFrame(endpoints),"diagnostics/allocation_endpoints.csv")
    save(pd.DataFrame(sens,columns=["trees","split","comparison","ties","change","opposite_ties"]),
         "diagnostics/allocation_splits.csv")
    save(pd.DataFrame(individual,columns=["trees","rule","comparison","person","accuracy_change"]),
         "diagnostics/allocation_people.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("--replay",action="store_true")
    opt = parser.parse_args()
    table = meta("dev")
    with threadpool_limits(limits=1):
        if not opt.replay:
            train(opt.cache,table)
        summarize(table)
