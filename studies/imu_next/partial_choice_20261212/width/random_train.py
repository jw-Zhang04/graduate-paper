"""Paired three-fold cross-validation by individual window or complete recording."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from train_width import HERE,PRIVATE,WIDTHS,METHODS,meta,features,forest,macro,persist
from audit_pairs import candidate_sets,RULES

N=582
SEEDS=np.arange(4101,4141)
MODES=("row","record")
P=HERE/"predictions"


def layout(seed):
    folds=np.empty((2,3*N),np.int8)
    rows=np.random.default_rng(seed).permutation(3*N)
    folds[0,rows]=np.repeat(np.arange(3),N)
    records=np.random.default_rng(seed).permutation(N)
    folds[1].reshape(-1,3)[records]=np.repeat(np.arange(3),N//3)[:,None]
    assert np.all(folds[1].reshape(-1,3).ptp(axis=1)==0)
    for fold in folds:
        np.testing.assert_array_equal(np.bincount(fold),[N]*3)
    return folds


def init(folder):
    global X,Y,LIMIT
    LIMIT=threadpool_limits(limits=1)
    dev=meta("dev")
    X=features(folder,"dev",dev).reshape(3,3,3*N,119)
    Y=np.repeat(dev.class_id.to_numpy(np.int8),3)
    assert len(Y)==N*3
    assert np.array_equal(X[:,0,:,66:],X[:,1,:,66:])
    assert np.array_equal(X[:,1,:,66:],X[:,2,:,66:])


def fit_fold(task):
    split,m,f,h=task
    fold=layout(split)[m]
    tr=np.flatnonzero(fold!=f)
    te=np.flatnonzero(fold==f)
    assert len(tr)==1164 and len(te)==582 and not np.intersect1d(tr,te).size
    if m==1:
        assert not np.intersect1d(tr//3,te//3).size
    flags=None
    if m==0:
        a=X[h,0,:,66:118]
        flags=np.array([[bool(v) for v in sets] for sets in candidate_sets(a[tr],a[te])])
    fits=np.empty((2,3))
    predictions=np.empty((2,3,len(te)),np.int8)
    for u in range(3):
        x=X[h,u]
        all_rows=x[np.r_[tr,te]]
        for k,seed in enumerate((split+1000,split+2000)):
            model=forest(seed,1).fit(x[tr],Y[tr])
            output=model.predict(all_rows)
            fits[k,u]=macro(Y[tr],output[:len(tr)])
            predictions[k,u]=output[len(tr):]
    return task,te,flags,fits,predictions


def target(split):
    return P/f"random_{split}.npz"


def train(cache,jobs,resume):
    d=meta("dev")
    begin=time.monotonic()
    P.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=init,initargs=(cache/PRIVATE,)) as pool:
        for seed in SEEDS:
            out=target(seed)
            folds=layout(seed)
            args=dict(folds=folds,split=seed,model_seeds=[seed+1000,seed+2000],
                      record=d.record.to_numpy(),widths=WIDTHS,methods=METHODS,modes=MODES,rules=RULES)
            if resume and out.exists():
                with np.load(out) as z:
                    for k,v in args.items():
                        np.testing.assert_array_equal(z[k],v)
                continue
            preds=np.full((2,3,2,3,3*N),-1,np.int8)
            fits=np.full((2,3,2,3,3),np.nan)
            masks=np.full((3,3*N,len(RULES)),-1,np.int8)
            tasks=[(seed,m,f,h) for m,f,h in np.ndindex(2,3,3)]
            for (s,m,f,h),test,flags,acc,pred in pool.map(fit_fold,tasks):
                assert s==seed and np.all(folds[m,test]==f)
                assert (preds[m,h][...,test]==-1).all()
                preds[m,h][...,test]=pred
                fits[m,h,:,:,f]=acc
                if m==0:
                    masks[h,test]=flags
            assert (preds>=0).all() and (masks>=0).all() and np.isfinite(fits).all()
            persist(out,pred=preds,train_f1=fits,flag=masks.astype(bool),**args)
            print(f"split {seed}, {108*(seed-4100)}/4320 fits, {time.monotonic()-begin:.1f}s",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    train(args.cache,args.jobs,args.resume)
