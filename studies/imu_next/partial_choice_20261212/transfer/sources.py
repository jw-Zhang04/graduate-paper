"""Cross the source of the training audio with that of movement/location, preserving all labels."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import time

import numpy as np
import pandas as pd

import train as tr
from train import NEW, MATCHED, K, HERE, tests, meta, forest, persist
from design import PRIVATE

HISTORY = HERE / "hybrid"
CELLS = ("00","01","10","11")


def eligible(test):
    count = test[test.status!="new_person"].groupby("person").status.nunique()
    ids = count.index[count==2].to_numpy()
    assert len(ids)==31
    return ids


def splice(pid,k,method):
    leave,plan=tr.REF[pid]
    own=plan[k]
    changed=own!=leave
    cols=slice(66,118)
    dev=tr.DEV
    y=dev.class_id.to_numpy()
    np.testing.assert_array_equal(y[own],y[leave])
    assert (dev.person.to_numpy()[own[changed]]==pid).all()
    assert (dev.platform.to_numpy()[own[changed]]==dev.platform.to_numpy()[leave[changed]]).all()
    observed=y[own[changed]]
    x0=tr.X[method,leave].reshape(-1,119)
    x1=tr.X[method,own].reshape(-1,119)
    z0=x0.copy()
    z1=x1.copy()
    z0[:,cols]=x1[:,cols]
    z1[:,cols]=x0[:,cols]
    static=np.repeat(~changed,3)
    assert np.array_equal(z0[static],z1[static])
    assert np.array_equal(z0[:,:66],x0[:,:66]) and np.array_equal(z0[:,118],x0[:,118])
    assert np.array_equal(z1[:,:66],x1[:,:66]) and np.array_equal(z1[:,118],x1[:,118])
    assert np.array_equal(z0[:,cols],x1[:,cols]) and np.array_equal(z1[:,cols],x0[:,cols])
    return (z0,z1),np.repeat(y[leave],3),np.unique(observed)


def job(spec):
    pid,k,method=spec
    all_x,y,known=splice(pid,k,method)
    target=tr.TEST.person.to_numpy()==pid
    test=tr.T[method,target].reshape(-1,119)
    actual=tr.TEST.class_id.to_numpy()[target]
    truth=np.repeat(actual,3)
    assert np.array_equal(np.isin(actual,known),tr.TEST.status.to_numpy()[target]=="seen")
    hard,mass,score=[],[],[]
    for x in all_x:
        model=forest(NEW[k],1).fit(x,y)
        assert np.array_equal(model.classes_,np.arange(K))
        p=model.predict_proba(test)
        hard.append(p.argmax(axis=1).reshape(-1,3))
        mass.append((100*p[:,known].sum(axis=1)).reshape(-1,3))
        score.append((100*p[np.arange(len(p)),truth]).reshape(-1,3))
    return k,method,np.array(hard),np.array(mass),np.array(score)


def fit_all(cache,jobs,resume):
    tr.check_fixed_choices()
    dev=meta("dev")
    test=tests()
    ids=eligible(test)
    plans, donors=tr.reference_lists(dev)
    pd.testing.assert_frame_equal(donors.astype("int64"),pd.read_csv(HERE/"donors.csv"))
    assert donors.loc[donors.person.isin(ids),"same_platform"].eq(1).all()
    HISTORY.mkdir(exist_ok=True)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=jobs,initializer=tr.init,initargs=(cache,plans)) as pool:
        for n,pid in enumerate(ids):
            path=HISTORY/f"person_{pid:02}.npz"
            records=test.loc[test.person==pid,"record"].to_numpy()
            if resume and path.exists():
                with np.load(path) as z:
                    for field,reference in (("record",records),("seeds",NEW),("branches",MATCHED),
                                            ("without",plans[pid][0]),("with_person",plans[pid][1])):
                        np.testing.assert_array_equal(z[field],reference)
                continue
            shape=(len(NEW),2,2,len(records),3)
            pred=np.full(shape,-1,np.int8)
            prior=np.full(shape,np.nan,np.float32)
            true=np.full(shape,np.nan,np.float32)
            tasks=product((pid,),range(len(NEW)),range(2))
            for k,m,h,p,t in pool.map(job,tasks):
                pred[k,m],prior[k,m],true[k,m]=h,p,t
            assert pred.min()>=0 and pred.max()<K and np.isfinite(prior).all() and np.isfinite(true).all()
            persist(path,pred=pred,history_probability=prior,truth_probability=true,
                    seeds=NEW,record=records,branches=MATCHED,without=plans[pid][0],
                    with_person=plans[pid][1],cells=CELLS[1:3])
            print("Crossed training sources",n+1,"of",len(ids),"elapsed",round(time.monotonic()-start,1),"s",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    fit_all(args.cache,args.jobs,args.resume)
