"""Apply one and the same context definition to every row, including all training rows."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from design import PRIVATE, PANELS, SEEDS, METHODS, LEVELS, meta, layout, plan, macro
from fit import forest, persist, key

WIDTHS=(84,168,257)
END=np.arange(2101,2141)
P=HERE/"predictions"
SUP=ROOT/"transfer"
assert not np.intersect1d(END,SEEDS).size


def tables():
    original=meta("locked").assign(batch="original")
    other=pd.read_csv(SUP/"tests.csv").assign(batch="additional")
    use=other.status!="new_person"
    combined=pd.concat([original,other[use]],ignore_index=True)
    assert len(original)==512 and use.sum()==412 and len(combined)==924
    assert combined.groupby("person").fold.nunique().max()==1
    return original,other,use.to_numpy(),combined


def features(folder,name,table):
    base="transfer/natural" if name=="transfer" else name
    with np.load(folder/(base+".npz")) as x,np.load(folder/"width"/(name+".npz")) as z:
        for a in (x,z):
            np.testing.assert_array_equal(a["record"],table.record)
        np.testing.assert_array_equal(z["lengths"],WIDTHS)
        audio=z["audio"]
        assert audio.shape==(3,len(table),3,52) and audio.dtype==np.float32
        np.testing.assert_array_equal(x["natural"],audio[0])
        out=np.empty((3,3,len(table),3,119),np.float32)
        out[...,:66]=x["acc"].transpose(1,0,2,3)
        out[...,66:118]=audio[:,None]
        out[...,118]=x["latitude"][:,None]
        assert np.isfinite(out).all()
        return out


def index_by_turn(dev,panel,turn):
    roles=plan(dev)[turn//3,turn%3]
    fold=dev.fold.to_numpy()
    assert np.all(fold[roles]==fold[roles[:,0],None])
    train,a,b=layout(roles[fold[roles[:,0]]!=panel])
    assert not np.intersect1d(train//3,b).size
    assert not np.isin(train,[*list(3*a),*list(3*a+2)]).any()
    assert (fold[train//3]!=panel).all()
    return train,a,b


def init(folder,stage):
    global LIMIT, X, Y, T, TASKS
    LIMIT=threadpool_limits(limits=1)
    dev=meta("dev")
    X=features(folder,"dev",dev)
    Y=dev.class_id.to_numpy(np.int8)
    TASKS={}
    if stage=="outer":
        old,new,use,test=tables()
        T=np.concatenate([features(folder,"locked",old),features(folder,"transfer",new)[:,:,use]],axis=2)
        for panel in PANELS:
            train=np.flatnonzero(dev.fold.to_numpy()!=panel)
            ix=np.flatnonzero((test.fold.to_numpy()==panel)|(panel==-1))
            if panel>=0:
                assert set(dev.iloc[train].person).isdisjoint(test.iloc[ix].person)
            TASKS[panel,-1]=(3*train[:,None]+np.arange(3)).ravel(),ix
    else:
        for panel,turn in product(PANELS,range(6)):
            train,a,b=index_by_turn(dev,panel,turn)
            TASKS[panel,turn]=train,np.r_[a,b]


def task(job):
    panel,turn,h,u,k=job
    train,ix=TASKS[panel,turn]
    x=X[h,u].reshape(-1,119)[train]
    y=Y[train//3]
    if turn==-1:
        seeds=END
        t=T[h,u,ix].reshape(-1,119)
    else:
        seeds=SEEDS
        t=X[h,u,ix][:,[0,2]].reshape(-1,119)
    stacked=np.vstack([x,t])
    out,train_score=[],[]
    for seed in seeds[k:k+4]:
        p=forest(seed,1).fit(x,y).predict(stacked)
        out.append(p[len(y):])
        train_score.append(macro(y,p[:len(y)]).item())
    return turn,h,u,k,np.array(out,dtype=np.int8),train_score


def path(stage,f):
    return P/f"{stage}_{f}.npz"


def fit_inner(pool,dev,panel):
    ids=np.flatnonzero(dev.fold.to_numpy()!=panel)
    pred=np.full((3,2,3,len(SEEDS),2,len(ids),2),-1,np.int8)
    fit=np.full((3,2,3,3,len(SEEDS)),np.nan)
    with np.load(key("roles",panel)) as z:
        np.testing.assert_array_equal(z["idx"],ids)
        np.testing.assert_array_equal(z["seeds"],SEEDS)
        pred[0]=np.take(z["pred"][:,0],[0,len(LEVELS)],axis=3)
        fit[0]=z["train"][:,:,0]
    spots=[]
    for turn in range(6):
        train,a,b=index_by_turn(dev,panel,turn)
        loc=np.searchsorted(ids,np.stack([a,b]))
        np.testing.assert_array_equal(ids[loc],np.stack([a,b]))
        spots.append(loc)
    specs=product((panel,),range(6),range(1,3),range(3),range(0,len(SEEDS),4))
    for turn,h,u,k,p,s in pool.map(task,specs):
        d,r=divmod(turn,3)
        fit[h,d,r,u,k:k+len(s)]=s
        v=p.reshape(len(s),2,-1,2)
        for side,loc in enumerate(spots[turn]):
            target=pred[h,d,u,k:k+len(s),side]
            assert (target[:,loc]==-1).all()
            target[:,loc]=v[:,side]
    assert (pred>=0).all() and np.isfinite(fit).all()
    persist(path("inner",panel),pred=pred,training=fit,idx=ids,seeds=SEEDS,
            record=dev.record.to_numpy()[ids],methods=METHODS,widths=WIDTHS)


def reference():
    old,new,use,_=tables()
    with np.load(SUP/"bridge.npz") as a,np.load(SUP/"regular.npz") as b:
        np.testing.assert_array_equal(a["record"],old.record)
        np.testing.assert_array_equal(b["record"],new.record)
        for z in (a,b):
            np.testing.assert_array_equal(z["seeds"],END)
            np.testing.assert_array_equal(z["branches"][:2],["common_g","native"])
        q=np.concatenate([a["old_pred"],b["pred"][:,:,:2,use]],axis=3)
        return q[:,:,::-1].transpose(0,2,1,3,4)


def fit_outer(pool,test,panel,ref):
    ids=np.flatnonzero((test.fold.to_numpy()==panel)|(panel==-1))
    pred=np.full((3,3,len(END),len(ids),3),-1,np.int8)
    fit=np.full(pred.shape[:3],np.nan)
    jobs=product((panel,),(-1,),range(3),range(3),range(0,len(END),4))
    for _,h,u,k,p,s in pool.map(task,jobs):
        pred[h,u,k:k+len(s)]=p.reshape(len(s),len(ids),3)
        fit[h,u,k:k+len(s)]=s
    assert (pred>=0).all() and np.isfinite(fit).all()
    np.testing.assert_array_equal(pred[0,:2],ref[int(panel>=0)][:,:,ids])
    persist(path("outer",panel),pred=pred,training=fit,idx=ids,seeds=END,
            record=test.record.to_numpy()[ids],methods=METHODS,widths=WIDTHS)


def main(cache,stage,n,resume):
    if stage=="outer":
        from choose_width import verify
        verify()
        ref=reference()
        test=tables()[-1]
    dev=meta("dev")
    P.mkdir(exist_ok=True)
    begin=time.monotonic()
    with ProcessPoolExecutor(max_workers=n,initializer=init,initargs=(cache/PRIVATE,stage)) as pool:
        for panel in PANELS:
            if resume and path(stage,panel).exists():
                with np.load(path(stage,panel)) as a:
                    np.testing.assert_array_equal(a["widths"],WIDTHS)
                    np.testing.assert_array_equal(a["methods"],METHODS)
                    np.testing.assert_array_equal(a["seeds"],SEEDS if stage=="inner" else END)
                    data=dev if stage=="inner" else test
                    np.testing.assert_array_equal(a["record"],data.record.to_numpy()[a["idx"]])
                continue
            if stage=="inner":
                fit_inner(pool,dev,panel)
            else:
                fit_outer(pool,test,panel,ref)
            print(stage,"panel",panel,"cumulative",round(time.monotonic()-begin,1),"s",flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("stage",choices=("inner","outer"))
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    main(args.cache,args.stage,args.jobs,args.resume)
