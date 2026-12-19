"""Cross-person calibration of a known-person acoustic audit; no outer features or labels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from design import HERE, PRIVATE, FOLDS, K, LEVELS, METHODS, SEEDS, layout, meta, plan, weights, save
from bootstrap import score_weighted
from select_model import best

OUT = HERE/"diagnostics"
BUDGET = (1,5)


def screen(dev, bank, queries, split):
    partition = dev.fold.to_numpy()
    person = dev.person.to_numpy()
    assert dev.groupby("person").fold.nunique().max() == 1
    # budget, direction, side, overlap, record, edge
    alarms = np.full((len(BUDGET),2,2,len(LEVELS),len(dev),2),-1,np.int8)
    calibration = []
    roles = plan(dev)
    for d,r in np.ndindex(2,3):
        train,a,b = layout(roles[d,r])
        who = person[train//3]
        assert np.all(person[a]==person[b])
        assert not np.intersect1d(train//3,b).size
        ref = bank.reshape(-1,52)[train]
        target = np.stack((queries[a],queries[b]))
        for fold in FOLDS:
            test = partition[a]==fold
            in_train = partition[train//3]!=fold
            assert set(who[in_train]).isdisjoint(who[~in_train])
            assert not set(person[a[test]]).intersection(person[a[~test]])
            scale = ref[in_train].std(axis=0)
            scale[scale==0] = 1.
            scores = np.full(target.shape[:-1],np.nan)
            for pid in np.unique(person):
                take = person[a]==pid
                z = target[:,take]
                gallery = ref[who==pid]
                assert len(gallery)==4*take.sum()
                dist = cdist(z.reshape(-1,52)/scale,gallery/scale)/np.sqrt(52)
                scores[:,take] = dist.min(axis=1).reshape(z.shape[:-1])
            assert np.isfinite(scores).all()
            assert (scores[0,:,4]==0).all() and (scores[1]>0).all()
            zero = np.sort(scores[:,~test,0,:].ravel())
            for u,q in enumerate(BUDGET):
                height = zero[len(zero)*q//100]
                assert (zero<height).sum()*100<=q*len(zero)
                calibration.append(dict(split=split, direction=d, rotation=r, fold=fold,
                                        budget=q, distance=height, calibration=len(zero),
                                        passed_as_alert=(zero<height).sum(),
                                        calibrators=np.unique(person[a[~test]]).size,
                                        held_people=np.unique(person[a[test]]).size))
                for side,record in enumerate((a,b)):
                    ix = record[test]
                    dest = alarms[u,d,side]
                    assert (dest[:,ix]==-1).all()
                    dest[:,ix]=(scores[side,test]<height).swapaxes(0,1)
    assert alarms.min()==0 and alarms.max()==1
    return alarms.astype(bool),calibration


def contrast(dev,p,mask,j):
    order = np.array([1,2,0])
    people, w = weights(dev)
    pi = np.searchsorted(people,dev.person)
    w = np.vstack((np.ones(len(people)),w)).astype(np.float32)
    detail, used, active = [],[],[]
    for d in (0,1):
        take = mask[d]
        ix = np.nonzero(take)[0]
        used.append(len(ix))
        y = dev.class_id.to_numpy()[ix]
        active.append(len(np.unique(y)))
        if not len(ix):
            continue
        # Validation at B uses the other direction for the same partner and background.
        z = np.stack([p[d][:,:,0],p[d][:,:,j],p[1-d][:,:,5],p[1-d][:,:,5+j]],axis=2)
        pred = z[...,take]
        value,_ = score_weighted(y,pi[ix],w,pred)
        for k in (0,1):
            one = 100*f1_score(y,pred[k,0,1],labels=np.arange(K),average="macro",zero_division=0)
            np.testing.assert_allclose(one,value[0,k,0,1],atol=1e-9)
        detail.append(value.mean(axis=2))
    counts = dict(targets=sum(used),first=used[0],second=used[1],classes_first=active[0],classes_second=active[1],
                  records=mask.any(axis=(0,2)).sum(),people=dev.person[mask.any(axis=(0,2))].nunique())
    if len(detail)<2:
        return counts
    score = (detail[0]+detail[1])/2
    gap = score[:,0]-score[:,1]
    a,b = gap[:,1]-gap[:,0],gap[:,3]-gap[:,2]
    x = a-b
    methods = [METHODS[order[best(score[0,order,i])]] for i in (0,1)]
    return dict(**counts,G0=gap[0,0],Gh=gap[0,1],choice0=methods[0],choiceh=methods[1],
                delta_A=a[0],delta_B=b[0],excess=x[0],
                A_low=np.quantile(a[1:],.025),A_high=np.quantile(a[1:],.975),
                E_low=np.quantile(x[1:],.025),E_high=np.quantile(x[1:],.975))


def main(cache):
    primary = meta("dev")
    with np.load(cache/PRIVATE/"dev.npz") as signals:
        np.testing.assert_array_equal(primary.record,signals["record"])
        bank = signals["natural"].astype(float)
        queries = signals["shifts"].astype(float)
    with np.load(HERE/"predictions"/"roles_-1.npz") as z:
        np.testing.assert_array_equal(z["seeds"],SEEDS)
        np.testing.assert_array_equal(z["idx"],np.arange(len(primary)))
        pred = z["pred"][:,0]
    gap = pd.read_csv(HERE/"gap_changes.csv")
    previous = gap[(gap["mode"]=="trees128")&(gap.unit=="native")&(gap.ref=="common_g")&
                   (gap.contrast=="excess")].set_index("h")
    rules,stats,residuals,grids = [],[],[],[]
    for split in ("official","balanced"):
        dev = primary
        if split=="balanced":
            t = pd.read_csv(HERE/"balanced"/"records.csv")
            dev = t[t.part=="dev"].reset_index(drop=True)
            np.testing.assert_array_equal(primary.record,dev.record)
        flags,policy = screen(dev,bank,queries,split)
        rules.extend(policy)
        grids.append(flags)
        for u,q in enumerate(BUDGET):
            for j,h in enumerate(LEVELS):
                for side in (0,1):
                    f=flags[u,:,side,j]
                    stats.append(dict(split=split,budget=q,side="AB"[side],h=h,queries=f.size,
                                      flagged=f.sum(),rate=100*f.mean(),any_record=f.any(axis=(0,2)).sum(),
                                      any_person=dev.person[f.any(axis=(0,2))].nunique()))
                if j:
                    metrics = contrast(dev,pred,~flags[u,:,0,j],j)
                    residuals.append(dict(split=split,budget=q,h=h,**metrics))
        print("Acoustic screening",split,"complete",flush=True)
    for j,h in enumerate(LEVELS[1:],start=1):
        out = contrast(primary,pred,np.ones((2,len(dev),2),bool),j)
        np.testing.assert_allclose(out["excess"],previous.loc[h,"difference"],rtol=0,atol=1e-8)
        residuals.append(dict(split="unfiltered",budget=0,h=h,**out))
    save(pd.DataFrame(rules),"diagnostics/screen_calibration.csv")
    save(pd.DataFrame(stats),"diagnostics/screen_rates.csv")
    save(pd.DataFrame(residuals),"diagnostics/screen_remaining.csv")
    np.savez_compressed(OUT/"screen_flags.npz",flags=np.stack(grids),splits=["official","balanced"],
                        budgets=BUDGET,views=LEVELS)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("cache",type=Path)
    with threadpool_limits(limits=1):
        main(ap.parse_args().cache)
