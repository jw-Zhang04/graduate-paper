"""Make soft targets for the 13 training users only. Original protocol in protocol.md."""
from pathlib import Path
import numpy as np, raw
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
P=Path(__file__).parent
SEEDS=[7201,7202,7203]
def fit(job):
    held,m,s=job
    X,U,Y=raw.X[m],raw.U,raw.Y
    probs=np.zeros((7,len(Y),2,12),dtype='float64')
    counts=np.zeros(probs.shape[:2],dtype=int)
    for a,b,c in raw.roles:
        keep=U[c]!=held
        a,b,c=a[keep],b[keep],c[keep]
        assert np.all(U[a]==U[b]) and np.all(U[a]==U[c]) and np.all(Y[a]==Y[b]) and np.all(Y[a]==Y[c])
        assert not (U[c]==held).any() and len(np.intersect1d(c,np.r_[a,b]))==0
        def estimate(tr,test):
            z=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=5,criterion='entropy',max_features='sqrt',
                class_weight='balanced',random_state=s,n_jobs=1).fit(tr.reshape(-1,tr.shape[-1]),Y[c].repeat(3))
            assert np.array_equal(z.classes_,np.arange(12))
            return z.predict_proba(test.reshape(-1,test.shape[-1])).reshape(test.shape[:-1]+(12,))
        ids=np.stack((a,b))
        pure=estimate(X[c],X[ids][:,:,::2])
        for d,p in zip(ids,pure):
            probs[0,d]+=p
            counts[0,d]+=1
        for w,g in enumerate(raw.G):
            tst=np.concatenate((X[ids][:,:,::2],g[ids][:,:,::2]),axis=-1)
            if w==0:
                shifted=np.concatenate((X[ids][:,:,::2],raw.shift[ids]),axis=-1)
                tests=np.stack([tst,shifted])
                keys=[1,5]
            else:
                tests=tst[None]
                keys=[3]
            for donor in [a,b]:
                tr=np.concatenate((X[c],g[c]),axis=-1)
                tr[:,1,32:]=g[donor,1]
                pred=estimate(tr,tests)
                for key,pr in zip(keys,pred):
                    for d,p in zip([a,b],pr):
                        k=key+int(d is donor)
                        probs[k,d]+=p
                        counts[k,d]+=1
    assert (counts[:,U!=held]==2).all() and not counts[:,U==held].any()
    probs=probs[:,U!=held]/2
    assert np.allclose(probs.sum(-1),1)
    return held,m,probs
if __name__=='__main__':
    raw.init()
    targets=np.zeros((14,2,7,495,2,12))
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=7,mp_context=mp.get_context('fork')) as pool:
        jobs=[(h,m,s) for h in range(14) for m in range(2) for s in SEEDS]
        for i,(held,m,probs) in enumerate(pool.map(fit,jobs)):
            targets[held,m][:,raw.U!=held]+=probs/len(SEEDS)
            if (i+1)%6==0: print('teacher fold',held+1,flush=True)
    names=['acc','natural_other','natural_own','wide_other','wide_own','shift_other','shift_own']
    np.savez_compressed(P/'teach.npz',p=targets.astype(np.float32),names=names,u=raw.U,y=raw.Y,
                       features=raw.X[:2,:,::2],roles=raw.roles)

