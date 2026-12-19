"""Verify every reconstructed 168-frame fold and independently replay the first and last partitions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from group_rows import group_rows
from train_width import PRIVATE,HERE,METHODS,meta
from choose_width import write
from random_train import target,SEEDS


def run(cache):
    folder=cache/PRIVATE
    t=meta("dev")
    with np.load(folder/"dev.npz") as q,np.load(folder/"width"/"dev.npz") as z:
        np.testing.assert_array_equal(q["record"],t.record)
        np.testing.assert_array_equal(z["record"],t.record)
        h=tuple(z["lengths"]).index(168)
        x=z["audio"][h].reshape(-1,52)
        acc=q["acc"]
        latitude=q["latitude"]
    group=group_rows(x)
    saved=pd.read_csv(HERE/"group_dev_ids.csv")
    np.testing.assert_array_equal(group,saved.width_168)
    # Only after group inference consult the source map for verification.
    assert len(np.unique(group))==582 and np.ptp(group.reshape(-1,3),axis=1).max()==0
    assert np.bincount(group).min()==np.bincount(group).max()==3
    y=np.repeat(t.class_id.to_numpy(),3)
    ref=pd.read_csv(HERE/"random_by_split.csv").query("width==168 and view=='record_all'").set_index("split")
    rows=[]
    for split in SEEDS:
        f=np.empty(582,int)
        f[np.random.default_rng(split).permutation(582)]=np.repeat(np.arange(3),194)
        assignment=f[group]
        with np.load(target(split)) as z:
            assert z["modes"][1]=="record" and z["widths"][h]==168
            np.testing.assert_array_equal(z["folds"][1],assignment)
            np.testing.assert_array_equal(z["methods"],METHODS)
            np.testing.assert_array_equal(z["record"],t.record)
            seeds=z["model_seeds"]
            pred=z["pred"][1,h]
        nfit=checked=0
        if split in (SEEDS[0],SEEDS[-1]):
            for u,method in enumerate(METHODS):
                data=np.column_stack((acc[:,u].reshape(-1,66),x,np.repeat(latitude,3))).astype(np.float32)
                for fold in range(3):
                    valid=assignment==fold
                    assert valid.sum()==582 and not np.intersect1d(group[valid],group[~valid]).size
                    for k,seed in enumerate(seeds):
                        model=ExtraTreesClassifier(n_estimators=128,criterion="entropy",bootstrap=False,
                            class_weight="balanced",min_samples_leaf=1,max_features="sqrt",n_jobs=1,random_state=int(seed))
                        model.fit(data[~valid],y[~valid])
                        np.testing.assert_array_equal(model.predict(data[valid]),pred[k,u,valid])
                        nfit+=1
                        checked+=int(valid.sum())
        values=[100*np.mean([f1_score(y,v,average="macro",labels=np.arange(15),zero_division=0)
                  for v in pred[:,u]]) for u in range(3)]
        np.testing.assert_allclose(values,ref.loc[split,list(METHODS)].astype(float),atol=1e-8)
        choice=max([1,2,0],key=lambda u:round(values[u],10))
        assert METHODS[choice]==ref.loc[split,"choice"]
        rows.append(dict(split=split,groups=582,rows=len(group),fold_differences=0,
             fits=nfit,replayed=checked,errors=0,choice=METHODS[choice],**dict(zip(METHODS,values))))
    write("group_replay",rows)
    print("Verified",3*len(rows),"folds,",sum(r["fits"] for r in rows),"refits,",
          sum(r["replayed"] for r in rows),"out-of-fold predictions. No differences.")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().cache)
