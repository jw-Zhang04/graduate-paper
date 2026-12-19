"""Shuffle whole-recording labels within person and initial role, preserving training margins."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from design import K, HERE, PRIVATE, SEEDS, METHODS, layout, plan, meta, macro, save
import fit

OUT = HERE/"diagnostics"
NAMES = ("A0","A83","B0","B83")
SLOTS = (0,3,5,8)


def randomize(dev):
    rng = np.random.default_rng(20261215)
    order = plan(dev)
    person = dev.person.to_numpy()
    y = dev.class_id.to_numpy(np.int8)
    perm = np.tile(y,(len(SEEDS),1))
    for block in order[0,0].T:
        for pid in np.unique(person):
            ix = block[person[block]==pid]
            assert len(ix)==len(set(y[ix]))>0
            perm[:,ix] = np.stack([rng.permutation(y[ix]) for _ in SEEDS])
    for d,r in np.ndindex(2,3):
        train,a,b = layout(order[d,r])
        for ix in (train//3, a, b):
            # Verify exactly the same person-by-label contingency table in every fit and evaluation.
            key = person[ix]*K
            expected = np.sort(key+y[ix])
            assert np.all(np.sort(key+perm[:,ix],axis=1)==expected)
    varied = dev.groupby("person").class_id.transform("nunique").to_numpy()>1
    assert np.all(perm[:,~varied]==y[~varied]) and np.all((perm[:,varied]!=y[varied]).any(axis=1))
    return perm,varied


def replay(cache,dev,perm):
    fit.initialize(cache/PRIVATE,"inner")
    pred = np.full((len(SEEDS),2,2,4,len(dev),2),-1,np.int8)
    for d,r in np.ndindex(2,3):
        train,a,b = layout(fit.GROUPS[d,r])
        for u in (0,1):
            x = fit.X[u].reshape(-1,119)[train]
            edge = np.take(fit.EDGE[u,np.r_[a,b]], [0,3],axis=1)
            for k,seed in enumerate(SEEDS):
                model = fit.forest(seed,1).fit(x,perm[k,train//3])
                saved = model.predict(edge.reshape(-1,119)).reshape(2,len(a),2,2)
                for side, rec in enumerate((a,b)):
                    for v in range(2):
                        pred[k,d,u,2*side+v,rec] = saved[side,:,v]
        print("Within-person negative control",1+3*d+r,"of 6",flush=True)
    assert pred.min()>=0
    fit.persist(OUT/"within_person.npz",pred=pred,labels=perm,seeds=SEEDS,views=NAMES,methods=METHODS[:2])
    return pred


def summarize(dev,perm,varied,within):
    y = dev.class_id.to_numpy(np.int8)
    with np.load(fit.key("roles",-1)) as z:
        true = np.take(z["pred"][:,0,:2],SLOTS,axis=3).transpose(2,0,1,3,4,5)
    with np.load(fit.PRED/"permuted.npz") as z:
        previous = np.take(z["pred"][:,:,0,:2],SLOTS,axis=3)
        shuffled = z["labels"]
    rows = []
    for kind,labels,p in (("true",np.tile(y,(len(SEEDS),1)),true),("global",shuffled,previous),
                          ("within",perm,within)):
        assert p.shape==within.shape
        for pop in (("multi","all","changed") if kind=="within" else ("multi","all")):
            for k,seed in enumerate(SEEDS):
                mask = varied if pop=="multi" else (y!=labels[k] if pop=="changed" else np.ones(len(dev),bool))
                truth = np.repeat(labels[k,mask],2)
                z = p[k][:,:,:,mask,:].reshape(2,2,4,-1)
                val = macro(truth,z)
                if k in (0,39):
                    for d,u,v in np.ndindex(2,2,4):
                        one = 100*f1_score(truth,z[d,u,v],average="macro",labels=np.arange(K),zero_division=0)
                        np.testing.assert_allclose(one,val[d,u,v],atol=1e-10)
                q = val.mean(axis=0)
                for m,unit in enumerate((*METHODS[:2],"native_minus_g")):
                    x = q[m] if m<2 else q[0]-q[1]
                    rows.append(dict(labels=kind,subset=pop,method=unit,seed=seed,
                                     people=dev.person[mask].nunique(),records=mask.sum(),
                                     classes=len(np.unique(truth)),changed=(labels[k,mask]!=y[mask]).sum(),
                                     **dict(zip(NAMES,x)),delta_A=x[1]-x[0],delta_B=x[3]-x[2],
                                     excess=(x[1]-x[0])-(x[3]-x[2])))
    table = pd.DataFrame(rows)
    save(table,"diagnostics/within_seeds.csv")
    result = []
    for (kind,pop,unit),sub in table.groupby(["labels","subset","method"],sort=False):
        avg = sub.drop(columns=["labels","subset","method","seed"]).mean().to_dict()
        result.append(dict(labels=kind,subset=pop,method=unit,**avg,
                           min_people=sub.people.min(),min_classes=sub.classes.min(),
                           positive_A=(sub.delta_A>1e-10).sum(),positive_excess=(sub.excess>1e-10).sum(),
                           excess_p025=sub.excess.quantile(.025),excess_p975=sub.excess.quantile(.975)))
    summary = pd.DataFrame(result)
    source = pd.read_csv(HERE/"permutation_scores.csv")
    for m in METHODS[:2]:
        row = summary[(summary.labels=="global")&(summary.subset=="all")&(summary.method==m)].iloc[0]
        expected = source[(source["mode"]=="trees128")&(source.method==m)].set_index("view")
        np.testing.assert_allclose(row[list(NAMES)].to_numpy(float),expected.loc[list(NAMES),"f1"],atol=1e-7)
    save(summary,"diagnostics/within_summary.csv")


if __name__ == "__main__":
    ap=ArgumentParser()
    ap.add_argument("cache",type=Path)
    ap.add_argument("--replay",action="store_true")
    opt=ap.parse_args()
    with threadpool_limits(limits=1):
        dev=meta("dev")
        labels,multi=randomize(dev)
        if opt.replay:
            with np.load(OUT/"within_person.npz") as a:
                np.testing.assert_array_equal(labels,a["labels"])
                pred=a["pred"]
        else:
            pred=replay(opt.cache,dev,labels)
        summarize(dev,labels,multi,pred)
