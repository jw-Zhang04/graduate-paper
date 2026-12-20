"""Grouped, all-natural teaching. Training leave-one-trial-out, evaluation leave-one-person-out."""
from pathlib import Path
import numpy as np, raw, sys
BLOCK=2 if "--pairs" in sys.argv else 1
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
P=Path(__file__).parent
def ticket(job):
    h,m,g=job
    x=raw.X[m] if not g else np.concatenate([raw.X[m],raw.G[1]],axis=-1)
    u,y=raw.U,raw.Y
    test=u//BLOCK==h
    q=np.zeros((len(y),2,12));scored=np.zeros(len(y))
    hold=[]
    for a,b,c in raw.roles:
        a,b,c=[v[u[v]//BLOCK!=h] for v in [a,b,c]]
        fit=np.r_[b,c]
        assert not (u[np.r_[fit,a]]//BLOCK==h).any()
        assert not np.intersect1d(fit,a).size and len(np.unique(np.r_[a,b,c]))==(~test).sum()
        for s in [7201,7202,7203]:
            clf=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=5,criterion='entropy',max_features='sqrt',
                class_weight='balanced',random_state=s,n_jobs=1).fit(x[fit].reshape(-1,x.shape[-1]),y[fit].repeat(3))
            assert np.array_equal(clf.classes_,np.arange(12))
            q[a]+=clf.predict_proba(x[a,::2].reshape(-1,x.shape[-1])).reshape(-1,2,12)/3.
            scored[a]+=1
            hold.append(clf.predict_proba(x[test,::2].reshape(-1,x.shape[-1])).reshape(-1,2,12))
    assert (scored[~test]==3).all() and (scored[test]==0).all()
    q[test]=np.mean(hold,axis=0)
    assert np.allclose(q.sum(-1),1)
    return job,q,np.stack(hold)
if __name__=='__main__':
    raw.init()
    pr=np.zeros((14//BLOCK,2,2,495,2,12),dtype='float32')
    models=np.zeros((2,2,9,495,2,12),dtype='float32')
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=7,mp_context=mp.get_context('fork')) as pool:
        for i,((h,m,g),q,hold) in enumerate(pool.map(ticket,list(np.ndindex(14//BLOCK,2,2)))):
            pr[h,m,g]=q
            models[m,g][:,raw.U//BLOCK==h]=hold
            if i%4==3:print('natural teachers',h+1,flush=True)
    assert np.allclose(models.sum(-1),1)
    np.savez_compressed(P/('natural_pairs.npz' if BLOCK==2 else 'natural_targets.npz'),p=pr,u=raw.U,y=raw.Y,individual=models,features=raw.X[:2,:,::2])

