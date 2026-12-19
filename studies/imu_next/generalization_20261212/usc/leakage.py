"""Development-only diagnostics. Contrast cross-window, whole-trial, and held-participant splits."""
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser

from prepare_usc import U,read,K,ORDER,np,pd
from models import FINAL,threadpool_limits,fit_predict,shuffled,window_ids

VIEWS=('row','trial','person')
COLUMNS=tuple(ORDER)+('perm200','perm400')


def splits(d):
    rng=np.random.default_rng(14421)
    rows=np.empty((3,len(FINAL),len(d)*3),np.int8)
    for j in range(len(FINAL)):
        rows[0,j]=rng.permutation(len(d)*3)%3
        rows[1,j]=np.repeat(rng.permutation(len(d))%3,3)
        rows[2,j]=np.repeat(d.fold.to_numpy(),3)
    assert (rows[1].reshape(len(FINAL),-1,3).ptp(axis=2)==0).all()
    assert (np.array([np.bincount(r) for z in rows[:2] for r in z])==len(d)).all()
    return rows


def layout(d):
    g=np.stack(list(d.groupby(['person','class_id']).indices.values()))
    rng=np.random.default_rng(14422)
    base=np.stack([rng.permutation(v) for v in g])
    forward=np.stack([np.roll(base,j,axis=1) for j in range(3)])
    return np.stack([forward,forward[:,:,[1,0,2]]])


def init():
    global TR,X,T,MAP,TARGET,LAYOUT,SHIFTS,LIMIT
    LIMIT=threadpool_limits(limits=1)
    TR,x,_,_,SHIFTS=read()
    X=x.reshape(len(ORDER),-1,64)
    T=TR.class_id.to_numpy()
    MAP=splits(TR)
    TARGET=shuffled(TR)
    LAYOUT=layout(TR)


def classify(spec):
    protocol,j,col=spec
    allocation=MAP[protocol,j]
    labels=TARGET[j] if col>=4 else T
    feature=[0,1,2,3,0,2][col]
    u=X[feature]
    p=np.full(len(u),-1,np.int8)
    for fold in np.unique(allocation):
        train,test=np.flatnonzero(allocation!=fold),np.flatnonzero(allocation==fold)
        if protocol>=1: assert not np.intersect1d(train//3,test//3).size
        if protocol==2: assert not set(TR.person.iloc[train//3])&set(TR.person.iloc[test//3])
        _,p[test]=fit_predict('leaf1',FINAL[j],u[train],labels[train//3],u[test])
    assert p.min()>=0
    return spec,p.reshape(-1,3)


def shifted(spec):
    # Fit on A middle and C all. B never in training. Each recording is both
    # A and B once per direction. The fitted classifier never sees the true labels of B.
    j,col=spec
    x=X[col]
    pp=np.full((2,2,2,len(TR),2),-1,np.int8)
    for direction,plan in enumerate(LAYOUT):
        for a,b,c in plan.transpose(0,2,1):
            train=np.column_stack((3*a+1,3*c,3*c+1,3*c+2)).ravel()
            assert not np.intersect1d(b,train//3).size
            assert (train[np.isin(train//3,a)]%3==1).all()
            ab=np.r_[a,b]
            target=x[(3*ab[:,None]+np.array([0,2])).ravel()].reshape(len(ab),2,64)
            moved=target.copy()
            moved[:,:,32:]=SHIFTS[ab]
            assert np.array_equal(moved[:,:,:32],target[:,:,:32])
            z=np.stack([target,moved])
            _,p=fit_predict('leaf1',FINAL[j],x[train],T[train//3],z.reshape(-1,64))
            p=p.reshape(2,2,len(a),2)
            for side,idx in enumerate([a,b]):
                v=pp[direction,side]
                assert (v[:,idx]==-1).all()
                v[:,idx]=p[:,side]
    assert pp.min()>=0
    return spec,pp


def run(n):
    init()
    jobs=[(v,j,c) for j in range(len(FINAL)) for v in range(3) for c in range(len(COLUMNS))]
    pred=np.full((3,len(FINAL),len(COLUMNS),len(TR),3),-1,np.int8)
    shift=np.full((len(FINAL),2,2,2,2,len(TR),2),-1,np.int8)
    print('Split fits',len(FINAL)*len(COLUMNS)*(3+3+7),'shift fits',len(FINAL)*2*6,flush=True)
    with ProcessPoolExecutor(max_workers=n,initializer=init) as pool:
        for i,(key,p) in enumerate(pool.map(classify,jobs),1):
            pred[key]=p
            if i%90==0: print(i,len(jobs),flush=True)
        assert pred.min()>=0
        np.savez_compressed(U/'splits.npz',pred=pred,folds=MAP,shuffle=TARGET,record=TR.record.to_numpy(),
                            seeds=FINAL,columns=COLUMNS,views=VIEWS)
        jobs=[(j,c) for j in range(len(FINAL)) for c in (0,1)]
        for key,p in pool.map(shifted,jobs):
            shift[key]=p
        assert shift.min()>=0
        np.savez_compressed(U/'move.npz',pred=shift,roles=LAYOUT,seeds=FINAL,record=TR.record.to_numpy())


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--jobs',type=int,default=5)
    run(p.parse_args().jobs)
