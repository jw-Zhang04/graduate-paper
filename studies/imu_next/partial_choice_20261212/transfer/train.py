"""Train only on the original development records; evaluate a fixed later analysis batch."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from design import K, PRIVATE, meta, macro, SEEDS, FINAL, FOLDS
from fit import forest, persist

NEW = np.arange(2101,2141)
BRANCHES = ("common_g","native","shuffle","motion","audio","no_lat","leaf5","majority")
MATCHED = BRANCHES[:2]
assert not np.intersect1d(np.r_[SEEDS,FINAL],NEW).size


def tests():
    return pd.read_csv(HERE/"tests.csv")


def check_fixed_choices():
    # No new selection. The original decisions in the five training folds are known.
    choices=pd.read_csv(HERE.parent/"choices.csv")
    chosen=choices[choices.policy.isin(["trees128/all/A0","trees128/all/A83"])]
    assert len(chosen)==12
    table=chosen.pivot(index="panel",columns="policy",values="method")
    assert list(table.index)==[-1,0,1,2,3,4]
    assert (table["trees128/all/A0"]=="common_g").all()
    assert (table["trees128/all/A83"]=="native").all()
    assert (chosen["mode"]=="trees128").all()


def matrices(path, table):
    with np.load(path) as a:
        np.testing.assert_array_equal(a["record"],table.record)
        z = np.empty((2,len(table),3,119), np.float32)
        z[..., :66] = a["acc"][:,[1,0]].transpose(1,0,2,3)
        z[...,66:118] = a["natural"]
        z[...,118] = a["latitude"][:,None]
    assert np.isfinite(z).all()
    return z


def permutations(dev):
    # One randomization of all training recordings per seed. Fold exclusions commute.
    g = np.random.default_rng(121205)
    y = dev.class_id.to_numpy()
    dest = np.tile(y,(len(NEW),1))
    for k in range(len(NEW)):
        for ix in dev.groupby("person",sort=True).indices.values():
            dest[k,ix]=g.permutation(y[ix])
    key = dev.person.to_numpy()*K
    assert (np.sort(key+y)==np.sort(key+dest,axis=1)).all()
    return dest.astype(np.int8)


def reference_lists(dev):
    # Row numbers address the development subset only.
    rng = np.random.default_rng(121206)
    plans, rows = {}, []
    for person, own in dev.groupby("person",sort=True):
        other = dev[dev.person!=person]
        old = other.index.to_numpy()
        chosen = np.tile(old, (len(NEW),1))
        options = []
        for c, block in own.groupby("class_id",sort=True):
            pool = other[other.class_id==c]
            same = pool[pool.platform==block.platform.iat[0]]
            eligible = same if len(same) else pool
            positions = {}
            for donor, candidate in eligible.groupby("person",sort=True):
                ix = candidate.index.to_numpy()
                dest = np.searchsorted(old,ix)
                assert len(block)==len(ix)==3 and np.array_equal(old[dest],ix)
                positions[donor] = dest
            options.append((c,block.index.to_numpy(),positions,np.array(list(positions)),int(bool(len(same)))))
        for k,seed in enumerate(NEW):
            for c, own_ix, positions, donors, matching in options:
                ref = int(rng.choice(donors))
                chosen[k,positions[ref]] = own_ix
                rows.append((person,seed,c,ref,matching,len(donors),len(old)))
        y = dev.class_id.to_numpy()
        assert np.all(y[chosen] == y[old])
        assert (dev.person.to_numpy()[chosen]==person).sum(axis=1).min()==len(own)
        assert np.all(np.diff(np.sort(chosen,axis=1),axis=1)>0)
        assert len(np.unique(y[old]))==K
        plans[int(person)] = (old,chosen)
    names = ["person","seed","class_id","donor","same_platform","eligible_donors","training_records"]
    return plans,pd.DataFrame(rows,columns=names)


def init(cache, plans):
    global DEV, TEST, X, T, P, REF, LIMIT
    LIMIT=threadpool_limits(limits=1)
    DEV, TEST = meta("dev"), tests()
    X = matrices(cache/PRIVATE/"dev.npz",DEV)
    T = matrices(cache/PRIVATE/"transfer"/"natural.npz",TEST)
    P = permutations(DEV)
    REF = plans


def regular_job(spec):
    panel, k, j = spec
    name = BRANCHES[j]
    train = np.flatnonzero(DEV.fold.to_numpy()!=panel)
    test = np.flatnonzero(TEST.fold.to_numpy()==panel) if panel>=0 else np.arange(len(TEST))
    assert len(test)
    if panel>=0:
        assert set(TEST.person.iloc[test]).isdisjoint(DEV.person.iloc[train])
    y = np.repeat(P[k,train] if name=="shuffle" else DEV.class_id.to_numpy()[train],3)
    unit = int(name=="native")
    cols = dict(motion=slice(0,66),audio=slice(66,118),no_lat=slice(0,118)).get(name,slice(0,119))
    x = np.ascontiguousarray(X[unit,train,:,cols]).reshape(len(y),-1)
    t = np.ascontiguousarray(T[unit,test,:,cols]).reshape(len(test)*3,-1)
    if name=="majority":
        label = np.bincount(y,minlength=K).argmax()
        pred = np.full(len(t),label)
        train_pred = np.full(len(y),label)
    else:
        clf = forest(NEW[k],5 if name=="leaf5" else 1).fit(x,y)
        pred = clf.predict(t)
        train_pred = clf.predict(x)
    return k,j,pred.astype(np.int8).reshape(-1,3),macro(y,train_pred).item()


def regular(pool, dev, test):
    # Full fit also predicts the few people missing from the development cohort.
    pred = np.full((2,len(NEW),len(BRANCHES),len(test),3),-1,np.int8)
    scores = np.full((6,len(NEW),len(BRANCHES)),np.nan)
    for panel in (-1,)+FOLDS:
        mask=(test.fold==panel).to_numpy() if panel>=0 else np.ones(len(test),bool)
        training=dev[dev.fold!=panel]
        assert len(training)>0 and mask.any()
        jobs = product((panel,),range(len(NEW)),range(len(BRANCHES)))
        for k,j,p,s in pool.map(regular_job,jobs,chunksize=2):
            view=pred[int(panel>=0),k,j]
            assert (view[mask]==-1).all()
            view[mask]=p
            scores[panel+1,k,j]=s
        print("Whole sample panel",panel,"done,",len(training),"training records,",mask.sum(),"tested",flush=True)
    assert pred.min()>=0 and pred.max()<K and np.isfinite(scores).all()
    persist(HERE/"regular.npz",pred=pred,training=scores,panels=np.arange(-1,5),seeds=NEW,
            record=test.record.to_numpy(),branches=BRANCHES,shuffle=permutations(dev))


def history_job(spec):
    person,k = spec
    leave, supplied = REF[person]
    y_dev = DEV.class_id.to_numpy()
    y = np.repeat(y_dev[leave],3)
    assert np.array_equal(y_dev[leave],y_dev[supplied[k]])
    previous = np.unique(y_dev[DEV.person.to_numpy()==person])
    assert np.unique(y).size==K
    ix = np.flatnonzero(TEST.person.to_numpy()==person)
    assert np.array_equal(TEST.status.to_numpy()[ix]=="seen", np.isin(TEST.class_id.to_numpy()[ix],previous))
    out = np.zeros((2,2,len(ix),3),np.int8)
    mass = np.empty_like(out,dtype=np.float32)
    true = np.empty_like(mass)
    labels = np.repeat(TEST.class_id.to_numpy()[ix],3)
    for j in range(2):
        t = T[j,ix].reshape(-1,119)
        for h,train in enumerate((leave,supplied[k])):
            x = X[j,train].reshape(-1,119)
            clf = forest(NEW[k],1).fit(x,y)
            p = clf.predict_proba(t)
            np.testing.assert_array_equal(clf.classes_,np.arange(K))
            out[j,h]=p.argmax(axis=1).reshape(-1,3)
            mass[j,h]=(100*p[:,previous].sum(axis=1)).reshape(-1,3)
            true[j,h]=(100*p[np.arange(len(labels)),labels]).reshape(-1,3)
    return k, out, mass, true


def history(pool,dev,test,resume,schedule,donors):
    directory=HERE/"history"
    directory.mkdir(exist_ok=True)
    plan=HERE/"donors.csv"
    if plan.exists():
        pd.testing.assert_frame_equal(donors.astype("int64"),pd.read_csv(plan))
    else:
        donors.to_csv(plan,index=False)
    people=sorted(set(dev.person)&set(test.person))
    start=time.monotonic()
    for i,pid in enumerate(people):
        ix=np.flatnonzero(test.person.to_numpy()==pid)
        path=directory/f"person_{pid:02}.npz"
        leave,supplied=schedule[pid]
        if resume and path.exists():
            with np.load(path) as z:
                for field,expected in [("record",test.record.to_numpy()[ix]),("seeds",NEW),
                                       ("without",leave),("with_person",supplied)]:
                    np.testing.assert_array_equal(z[field],expected)
            continue
        pred=np.full((len(NEW),2,2,len(ix),3),-1,np.int8)
        mass=np.empty_like(pred,dtype=np.float32)
        true=np.empty_like(mass)
        for k, a, b, c in pool.map(history_job,product((pid,),range(len(NEW)))):
            pred[k],mass[k],true[k]=a,b,c
        assert pred.min()>=0 and pred.max()<K and np.isfinite(mass).all() and np.isfinite(true).all()
        persist(path,pred=pred,history_probability=mass,truth_probability=true,
                record=test.record.to_numpy()[ix],seeds=NEW,branches=MATCHED,
                without=leave,with_person=supplied)
        print("Matched prior",i+1,"of",len(people),"elapsed",round(time.monotonic()-start,1),"s",flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("stage",choices=("regular","history"))
    parser.add_argument("--jobs",type=int,default=5)
    parser.add_argument("--resume",action="store_true")
    opts=parser.parse_args()
    check_fixed_choices()
    dev,test=meta("dev"),tests()
    assert test.record.is_unique
    source=pd.read_csv(opts.cache/PRIVATE/"transfer"/"candidates.csv").iloc[test.record]
    previous=pd.read_csv(opts.cache/PRIVATE/"manifest.csv")
    assert not len(source[["person","timestamp"]].merge(previous[["person","timestamp"]]))
    pd.testing.assert_frame_equal(test,source[list(test.columns)].reset_index(drop=True))
    assert set(dev.person).isdisjoint(test.loc[test.status=="new_person","person"])
    assert test[["person","fold"]].merge(dev[["person","fold"]].drop_duplicates(),on="person").eval(
        "fold_x == fold_y").all()
    plans, donors=reference_lists(dev) if opts.stage=="history" else (None,None)
    with ProcessPoolExecutor(max_workers=opts.jobs,initializer=init,initargs=(opts.cache,plans)) as pool:
        if opts.stage=="regular":
            regular(pool,dev,test)
        else:
            history(pool,dev,test,opts.resume,plans,donors)
