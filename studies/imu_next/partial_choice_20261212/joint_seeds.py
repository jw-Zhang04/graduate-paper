"""Reweight participants and the two disjoint seed sets, always redoing policy selection."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from design import HERE, K, DRAWS, PANELS, VIEWS, SEEDS, FINAL, meta, save
from select_model import read_panel, best
from bootstrap import support, counts, as_f1, score_weighted
from outer import predictions, REGIMES

RULES = ("A0","A83","B0","D","g")
NAMES = ["trees128/all/"+s for s in RULES[:-1]] + ["trees128/fixed/common_g"]
SCENARIOS = ("people","seeds","both")


def seed_weights(seed_set, seed):
    n = len(seed_set)
    freq = np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=DRAWS)
    return np.vstack((np.ones(n),freq))/n


def select(dev, people, w, inner):
    runs = []
    order = np.array([1,2,0])
    for f in PANELS:
        part, p, _ = read_panel(dev,f)
        y = np.repeat(part.class_id.to_numpy(),2)
        who = np.repeat(np.searchsorted(people,part.person),2)
        z = np.take(p[:,0], [VIEWS.index(v) for v in RULES[:-1]],axis=3)
        scored,_ = score_weighted(y,who,w,z.reshape(*z.shape[:-2],-1))
        a = scored.mean(axis=1)
        by_person = a.mean(axis=2).swapaxes(1,2)
        by_seed = np.einsum("ukv,bk->bvu",a[0],inner)
        joint = np.einsum("bukv,bk->bvu",a,inner)
        choices = order[best(np.stack((by_person,by_seed,joint))[...,order])]
        runs.append(np.concatenate([choices,np.ones_like(choices[...,:1])],axis=-1))
    return np.stack(runs,axis=1)


def score(test, models, people, w, outer, routes):
    y = np.repeat(test.class_id.to_numpy(),3)
    pi = np.repeat(np.searchsorted(people,test.person),3)
    classes = w @ support(y,pi,len(people))
    group = test.drop_duplicates("person").set_index("person").loc[people,"fold"].to_numpy()
    hist = counts(y,pi,len(people),models[:3].reshape(-1,len(y))).reshape(len(people),-1)
    values = np.empty((3,len(w),len(RULES)))
    for start in range(0,len(w),64):
        sl = slice(start,start+64)
        n = len(w[sl])
        sums = np.zeros((3,n,len(RULES),len(FINAL),2,K),np.float32)
        for f in range(routes.shape[1]):
            keep = (group==f) | (routes.shape[1]==1)
            weighted = (w[sl,keep] @ hist[keep]).reshape(n,3,len(FINAL),2,K)
            fixed = hist[keep].sum(0).reshape(3,len(FINAL),2,K)
            for index in (0,2):
                sums[index] += weighted[np.arange(n)[:,None],routes[index,f,sl]]
            sums[1] += fixed[routes[1,f,sl]]
        for index in range(3):
            actual = np.broadcast_to(classes[0],(n,K)) if index==1 else classes[sl]
            f1 = as_f1(sums[index].reshape(n,-1,2,K),actual).reshape(n,len(RULES),len(FINAL))
            values[index,sl] = f1.mean(-1) if index==0 else np.einsum("bpk,bk->bp",f1,outer[sl])
    return values


def main():
    dev, test = meta("dev"), meta("locked")
    u, v = seed_weights(SEEDS,7712),seed_weights(FINAL,7713)
    with np.load(HERE/"resampling.npz") as a, np.load(HERE/"outer_by_seed.npz") as b:
        names = a["policies"].tolist()
        assert names == b["policies"].tolist() and not np.intersect1d(SEEDS,FINAL).size
        indices = [names.index(s) for s in NAMES]
        people = a["people"]
        w = a["weights"][:1+DRAWS].astype(np.float32)
        original = a["selected"][:,:1+DRAWS][:,:,indices]
        reference = b["resampled"][:,1,:1+DRAWS][:,:,indices]
    routes = select(dev,people,w,u)
    np.testing.assert_array_equal(routes[0],original)
    pred,_ = predictions(test)
    results = []
    for r,regime in enumerate(REGIMES):
        block = routes[:,:1] if r==0 else routes[:,1:]
        scores = score(test,pred[r],people,w,v,block)
        np.testing.assert_allclose(scores[0],reference[r],atol=1e-8,rtol=0)
        for t,scenario in enumerate(SCENARIOS):
            np.testing.assert_allclose(scores[t,0],reference[r,0],atol=1e-8,rtol=0)
            for a,b in ((0,1),(2,1),(3,1),(2,4),(3,4)):
                diff = scores[t,:,a]-scores[t,:,b]
                same = np.all(block[t,:,:,a]==block[t,:,:,b],axis=0)
                assert np.all(abs(diff[same])<1e-10)
                z = diff[1:]
                results.append(dict(regime=regime,scenario=scenario,a=RULES[a],b=RULES[b],
                                    difference=diff[0],p025=np.quantile(z,.025),p975=np.quantile(z,.975),
                                    sd=z.std(ddof=1),pos=(z>1e-10).sum(),zero=(abs(z)<=1e-10).sum(),
                                    neg=(z< -1e-10).sum(),same_all=same[1:].sum(),draws=len(z)))
    save(pd.DataFrame(results),"joint_seeds.csv")
    print("All participant-only choices and scores match the primary resampling run.")


if __name__ == "__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    ap.parse_args()
    with threadpool_limits(limits=2):
        main()
