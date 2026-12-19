"""Independent negative-control replay and one-modality ablations on development data."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from design import HERE, PRIVATE, SEEDS, K, meta, save, macro

OUT = HERE/"diagnostics"
VIEWS = ["A0","A83","B0","B83"]
VIEW_INDEX = [0,3,5,8]
FIELDS = ["motion_native","motion_g","audio","both_native","both_g"]


def estimator(seed):
    return ExtraTreesClassifier(n_estimators=128, min_samples_leaf=1, random_state=int(seed),
                                class_weight="balanced", max_features="sqrt", criterion="entropy",
                                bootstrap=False, n_jobs=1)


def data(dev):
    with np.load(HERE/"predictions"/"permuted.npz") as f:
        random = f["labels"]
        np.testing.assert_array_equal(f["seeds"],SEEDS)
        permuted = f["pred"]
    with np.load(HERE/"predictions"/"roles_-1.npz") as f:
        fitted = f["pred"]
    truth = dev.class_id.to_numpy(dtype=np.int8)
    rng = np.random.default_rng(20261214)
    np.testing.assert_array_equal(random, [rng.permutation(truth) for _ in range(40)])
    labels = np.stack((np.broadcast_to(truth,random.shape),random))
    both = np.stack((fitted[:,3,:2].transpose(2,0,1,3,4,5), permuted[:,:,3,:2]))
    return labels, permuted[:,:,0,:2], np.take(both, VIEW_INDEX,axis=4)


def run(cache,dev,labels,full,replay_only):
    with np.load(cache/PRIVATE/"dev.npz") as f:
        np.testing.assert_array_equal(f["record"],dev.record)
        x, sound, shift, lat = (f[k] for k in ("acc","natural","shifts","latitude"))
    index = pd.Index(dev.record)
    roles = pd.read_csv(HERE/"roles.csv")
    hard = np.full((2,len(SEEDS),2,3,4,len(dev),2),-1,np.int8)
    checks = []
    for (d,r), panel in roles.groupby(["direction","round"]):
        a,b,c = (index.get_indexer(panel[col]) for col in "ABC")
        np.testing.assert_array_equal(np.sort(np.r_[a,b,c]),np.arange(len(dev)))
        # Construct one row at a time using the recorded rotation schedule and window slot.
        train = [(i,j) for ac in zip(a,c) for i,j in ((ac[0],1),(ac[1],0),(ac[1],1),(ac[1],2))]
        rec,slot = np.array(train).T
        edges = [(i,j,h) for group in (a,b) for h in (0,3) for i in group for j in (0,1)]
        record,edge,offset = np.array(edges).T
        assert set(zip(rec,slot)).isdisjoint(zip(record,edge*2))
        assert not set(b).intersection(rec)
        z = [(x[rec,u,slot], x[record,u,edge*2]) for u in (0,1)]
        z.append((sound[rec,slot],shift[record,offset,edge]))
        for u in (0,1):
            k = [0,7,14,21,30,39][3*d+r]
            tr = np.column_stack((z[u][0],z[2][0],lat[rec]))
            te = np.column_stack((z[u][1],z[2][1],lat[record]))
            y = labels[1,k,rec]
            p = estimator(SEEDS[k]).fit(tr,y).predict(te).reshape(4,len(a),2)
            saved = full[k,d,u]
            ref = np.stack([saved[v,ix] for v,ix in zip(VIEW_INDEX,(a,a,b,b))])
            np.testing.assert_array_equal(p,ref)
            checks.append(dict(direction=d, rotation=r, method=FIELDS[u], seed=SEEDS[k],
                               predictions=p.size, differences=(p!=ref).sum()))
    save(pd.DataFrame(checks),"diagnostics/permutation_replay.csv")
    print("Independent negative control matches",sum(x["predictions"] for x in checks),flush=True)
    if replay_only:
        return None
    for (d,r),panel in roles.groupby(["direction","round"]):
        a,b,c = (index.get_indexer(panel[col]) for col in "ABC")
        rec = np.column_stack((a,c,c,c)).ravel()
        slot = np.tile([1,0,1,2],len(a))
        target = np.concatenate((a,a,b,b))
        record = np.repeat(target,2)
        edge = np.tile([0,1],len(target))
        offset = np.repeat([0,3,0,3],2*len(a))
        z = [(x[rec,u,slot], x[record,u,edge*2]) for u in (0,1)]
        z.append((sound[rec,slot],shift[record,offset,edge]))
        for u,(tr,te) in enumerate(z):
            for kind,k in np.ndindex(2,len(SEEDS)):
                y = labels[kind,k,rec]
                pred = estimator(SEEDS[k]).fit(tr,y).predict(te).reshape(4,len(a),2)
                for v,idx in enumerate((a,a,b,b)):
                    hard[kind,k,d,u,v,idx] = pred[v]
        print("One sensor",1+3*d+r,"of 6",flush=True)
    assert hard.min() >= 0
    np.testing.assert_array_equal(hard[:,:,:,:2,0::2],hard[:,:,:,:2,1::2])
    np.savez_compressed(OUT/"single_sensor.npz",pred=hard,seeds=SEEDS,inputs=FIELDS[:3],views=VIEWS)
    return hard


def summary(labels,full,both,hard):
    rows = []
    for kind, truth in enumerate(labels):
        p = full if kind else None
        values = both[kind] if hard is None else np.concatenate((hard[kind],both[kind]), axis=2)
        scores = []
        for k,y in enumerate(truth):
            target = np.repeat(y,2)
            z = values[k]
            scores.append(macro(target,z.reshape(*z.shape[:-2],-1)).mean(axis=0))
            if p is not None:
                for d,u,v in np.ndindex(2,2,4):
                    val = f1_score(target,p[k,d,u,VIEW_INDEX[v]].ravel(),
                                   labels=np.arange(K),average="macro",zero_division=0)
                    rows.append((k,d,u,v,100*val))
        if hard is not None:
            scores = np.stack(scores)
            for u,field in enumerate(FIELDS):
                for v,name in enumerate(VIEWS):
                    x = scores[:,u,v]
                    yield dict(labels=("true","permuted")[kind],inputs=field,view=name,f1=x.mean(),
                               p025=np.quantile(x,.025),p975=np.quantile(x,.975))
    before = pd.read_csv(HERE/"permutation_scores.csv")
    for u,unit in enumerate(("native","common_g")):
        for v,view in enumerate(VIEWS):
            f1 = np.mean([z for _,_,i,j,z in rows if (i,j)==(u,v)])
            expected = before[(before["mode"]=="trees128") & (before.method==unit)&(before.view==view)]
            np.testing.assert_allclose(f1, expected.f1.item(), rtol=0,atol=1e-7)
    print("sklearn scores matched",len(rows),flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("cache",type=Path)
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--replay",action="store_true")
    args=ap.parse_args()
    dev=meta("dev")
    with threadpool_limits(limits=1):
        labels,full,both=data(dev)
        if args.replay:
            with np.load(OUT/"single_sensor.npz") as saved:
                hard=saved["pred"]
        else:
            hard=run(args.cache,dev,labels,full,args.check)
        table=pd.DataFrame(summary(labels,full,both,hard))
        if not table.empty:
            save(table,"diagnostics/single_sensor.csv")
