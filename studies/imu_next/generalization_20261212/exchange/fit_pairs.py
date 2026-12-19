"""Switch only one training slot, score both participants on the same two fitted models."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations,product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

Q=Path(__file__).resolve().parent
P=Q.parent
sys.path.insert(0,str(P))
from models import estimator,threadpool_limits

SETS=['usc','utd','fihi']
SEEDS=np.arange(10101,10125).reshape(12,2)


def source(name):
    if name=='fihi':
        sys.path.insert(0,str(P/'fihi'))
        from fetch import CACHE
        d=pd.read_csv(P/'fihi'/'records.csv')
        assert d.eligible.eq(1).all()
        with np.load(CACHE/'features.npz') as z:
            np.testing.assert_array_equal(z['record'],d.record)
            np.testing.assert_array_equal(z['keys'],d[['person','class_id','trial']])
            x=np.concatenate([z['raw'],z['sound']],axis=-1)
    else:
        sys.path.insert(0,str(P/'sampling'))
        from refit import sources
        a,b,c,e=sources('usc' if name=='usc' else 'center')
        d=pd.concat([a,c],ignore_index=True)
        x=np.concatenate([b,e])
    assert x.shape[:2]==(len(d),3) and np.isfinite(x).all()
    return d[['record','person','class_id','trial']].copy(),x


def allocation(rng,k):
    groups=[np.arange(k)] if k!=27 else [np.arange(21),np.arange(21,k)]
    a=np.zeros((k,6),bool)
    for labels in groups:
        order=rng.permutation(labels)
        for c in range(0,len(order),2):
            v=rng.permutation(6)
            a[order[c],v[:3]]=True
            if c+1<len(order): a[order[c+1],v[3:]]=True
    assert (a.sum(1)==3).all() and np.ptp(a.sum(0))<=1
    return np.stack([a,~a])


def design(name,d):
    k=d.class_id.nunique()
    assert d.record.is_unique and not d.duplicated(['person','class_id','trial']).any()
    grid=np.full((d.person.max()+1,k,d.trial.max()+1),-1,np.int32)
    grid[d.person,d.class_id,d.trial]=np.arange(len(d))
    ntr=2 if name=='fihi' else 3
    users=np.flatnonzero((grid[:,:,1:ntr+1]>=0).all(axis=(1,2)))
    assert len(users)==dict(usc=11,utd=8,fihi=15)[name]
    pairs=np.array(list(combinations(users,2)))
    rng=np.random.default_rng([14471,k])
    common=np.empty((len(pairs),12,5),int)
    train=np.full((len(pairs),12,2,2,k,3),-1,np.int32)
    test=np.full((len(pairs),12,2,k,2 if name=='usc' else 1),-1,np.int32)
    slots=np.empty((len(pairs),12,2,k),bool)
    for i,pair in enumerate(pairs):
        candidates=np.setdiff1d(users,pair)
        for r in range(12):
            fixed=rng.choice(candidates,5,replace=False)
            common[i,r]=fixed
            trial=r%ntr+1
            future=[3-trial] if name=='fihi' else ([4,5] if name=='usc' else [4])
            active=allocation(rng,k)
            slots[i,r]=active[:,:,5]
            take=grid[pair][:,:,future]
            take[:,(take<0).any(axis=0)]=-1
            test[i,r]=take
            for m,target in enumerate(pair):
                who=np.r_[fixed,target]
                for turn,mask in enumerate(active):
                    c,j=np.nonzero(mask)
                    train[i,r,turn,m]=grid[who[j],c,trial].reshape(k,3)
            v=train[i,r]
            assert (v>=0).all() and not np.isin(take,v).any()
            assert np.all((v[:,0]!=v[:,1]).sum(2)==slots[i,r])
            assert (v[:,0,:,:2]==v[:,1,:,:2]).all()
            assert all(np.unique(v[:,m]).size==6*k for m in [0,1])
    return dict(train=train,test=test,pairs=pairs,common=common,slots=slots,seeds=SEEDS,record=d.record.to_numpy())


def init(x,y,train,test):
    global X,Y,TRAIN,TEST,LIMIT
    LIMIT=threadpool_limits(1)
    X=x
    Y=y
    TRAIN=train
    TEST=test


def predict(job):
    i,r=job
    te=TEST[i,r]
    ok=te>=0
    z=X[te[ok]].reshape(-1,X.shape[-1])
    result=np.full((2,2)+te.shape+(3,),-1,np.int8)
    for turn,m in product(range(2),range(2)):
        ids=TRAIN[i,r,turn,m].ravel()
        model=estimator('leaf1',SEEDS[r,turn])
        model.fit(X[ids].reshape(-1,X.shape[-1]),np.repeat(Y[ids],3))
        result[turn,m][ok]=model.predict(z).reshape(-1,3)
    return job,result


def run(name,jobs):
    d,x=source(name)
    a=design(name,d)
    path=Q/(name+'_plan.npz')
    if path.exists():
        with np.load(path) as z:
            for k,v in a.items(): np.testing.assert_array_equal(z[k],v)
    else: np.savez_compressed(path,**a)
    test=a['test']
    p=np.full(test.shape[:2]+(2,2)+test.shape[2:]+(3,),-1,np.int8)
    args=x,d.class_id.to_numpy(),a['train'],test
    tasks=list(product(range(len(test)),range(12)))
    print(name,len(a['pairs']),'pairs',4*len(tasks),'fits',flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=init,initargs=args) as pool:
        for n,((i,r),pred) in enumerate(pool.map(predict,tasks,chunksize=2),1):
            p[i,r]=pred
            if n%210==0:print(name,n*4,flush=True)
    assert (p.max()<d.class_id.nunique()) and np.all((p>=0)==(test[:,:,None,None,:,:,:,None]>=0))
    np.savez_compressed(Q/(name+'_pred.npz'),pred=p,pairs=a['pairs'],seeds=SEEDS,record=a['record'])
    print(name,'saved',int((p>=0).sum()),'predictions',flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('source',choices=SETS+['inertial'])
    parser.add_argument('--jobs',type=int,default=7)
    opt=parser.parse_args()
    for name in (SETS[:2] if opt.source=='inertial' else [opt.source]): run(name,opt.jobs)
