"""Train with labels shuffled only within participant and main activity. No selection."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train import (HERE, PRIVATE, K, NEW, BRANCHES, FOLDS, check_fixed_choices,
                   meta, tests, matrices, persist, forest)
from design import macro

METHODS = ("common_g", "native", "no_lat", "motion", "audio")


def grouping(dev, t):
    ref = dev[["class_id", "label"]].drop_duplicates().sort_values("class_id")
    np.testing.assert_array_equal(ref.class_id, np.arange(K))
    families = ref.label.str.split(" ", n=1).str[0]
    assert sorted(set(families)) == ["Cycling", "Lying", "Running", "Sitting", "Standing", "Walking"]
    fam = pd.Categorical(families).codes.astype(int)
    d = dev.assign(family=fam[dev.class_id])
    v = t.assign(family=fam[t.class_id])
    sizes = d.groupby(["person", "family"]).class_id.nunique()
    idx = pd.MultiIndex.from_frame(v[["person", "family"]])
    counts = sizes.reindex(idx, fill_value=0).to_numpy()
    tag = np.select([(t.status=="new_person"), (t.status=="seen") & (counts>=2),
                     t.status=="seen", counts>0],
                    ["outside", "multi", "single", "new_context"], "new_family")
    assert t.loc[tag=="multi","person"].nunique()==27 and (tag=="multi").sum()==180
    assert (tag=="new_family").sum()==(tag=="new_context").sum()==34
    assert (sizes>1).sum()==45 and sizes[sizes>1].sum()*3==315
    return fam, d, tag


def mappings(d, fam):
    rng = np.random.default_rng(121208)
    y = d.class_id.to_numpy()
    perm = np.tile(y, (len(NEW),1))
    groups = [b.index.to_numpy() for _,b in d.groupby(["person","family"],sort=True)
              if b.class_id.nunique()>1]
    for k in range(len(NEW)):
        for ix in groups:
            perm[k,ix] = rng.permutation(y[ix])
    assert (fam[perm]==fam[y]).all()
    for panel in (-1,)+FOLDS:
        use = d.fold.to_numpy()!=panel
        key = K*d.person.to_numpy()[use]
        assert (np.sort(key+y[use])==np.sort(perm[:,use]+key,axis=1)).all()
    return perm


def init(path):
    global LIMIT, DEV, TEST, X, T, PERM
    LIMIT=threadpool_limits(limits=1)
    DEV,TEST=meta("dev"),tests()
    X=matrices(path/PRIVATE/"dev.npz",DEV)
    T=matrices(path/PRIVATE/"transfer"/"natural.npz",TEST)
    fam,d,_=grouping(DEV,TEST)
    PERM=mappings(d,fam)


def job(task):
    panel,k,j=task
    name=METHODS[j]
    xsel=DEV.fold.to_numpy()!=panel
    tsel=(TEST.fold.to_numpy()==panel) | (panel<0)
    if panel>=0:
        assert set(DEV.person[xsel]).isdisjoint(TEST.person[tsel])
    unit=int(name=="native")
    cols={"motion":slice(0,66),"audio":slice(66,118),"no_lat":slice(0,118)}.get(name,slice(0,119))
    x=X[unit,xsel,:,cols].reshape(3*xsel.sum(),-1)
    t=T[unit,tsel,:,cols].reshape(3*tsel.sum(),-1)
    def get(y):
        y=np.repeat(y[xsel],3)
        model=forest(NEW[k],1).fit(x,y)
        return model.predict(t).reshape(-1,3),macro(y,model.predict(x)).item()
    p,s=get(PERM[k])
    original=get(DEV.class_id.to_numpy()) if k in (0,len(NEW)-1) else None
    return k,j,p,s,original


def fit(path,workers):
    dev,t=meta("dev"),tests()
    fam,d,tag=grouping(dev,t)
    perm=mappings(d,fam)
    with np.load(HERE/"regular.npz") as a:
        np.testing.assert_array_equal(a["seeds"],NEW)
        np.testing.assert_array_equal(a["branches"],BRANCHES)
        np.testing.assert_array_equal(a["record"],t.record)
        idx=[BRANCHES.index(x) for x in METHODS]
        real=a["pred"][:,:,idx]
        realfit=a["training"][:,:,idx]
    start=time.monotonic()
    out=np.full_like(real,-1)
    fit=np.full_like(realfit,np.nan)
    check=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(path,)) as pool:
        for panel in (-1,)+FOLDS:
            select=(t.fold.to_numpy()==panel) | (panel<0)
            r=int(panel>=0)
            jobs=product((panel,),range(len(NEW)),range(len(METHODS)))
            for k,j,p,s,old in pool.map(job,jobs,chunksize=2):
                assert (out[r,k,j,select]==-1).all()
                out[r,k,j,select]=p
                fit[panel+1,k,j]=s
                if old is not None:
                    np.testing.assert_array_equal(old[0],real[r,k,j,select])
                    np.testing.assert_allclose(old[1],realfit[panel+1,k,j],atol=1e-9)
                    check.append(dict(panel=panel,seed=NEW[k],method=METHODS[j],windows=old[0].size,
                                      differences=0,training_f1_error=abs(old[1]-realfit[panel+1,k,j])))
            print("Context label shuffle panel",panel,"elapsed",round(time.monotonic()-start,1),"s",flush=True)
    assert (out>=0).all() and out.max()<K and np.isfinite(fit).all()
    persist(HERE/"context.npz",seeds=NEW,branches=METHODS,record=t.record.to_numpy(),family=fam,
            tag=tag,permutation=perm,pred=out,training=fit)
    pd.DataFrame(check).to_csv(HERE/"verification_context_original.csv",index=False)
    print("Training labels changed per fit",np.mean((perm!=dev.class_id.to_numpy()).sum(axis=1)),
          "original prediction checks",sum(v["windows"] for v in check))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs",type=int,default=3)
    opts=parser.parse_args()
    check_fixed_choices()
    fit(opts.cache,opts.jobs)
