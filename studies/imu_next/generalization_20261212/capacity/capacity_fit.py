"""Compare model capacity and split unit on the same 582 development recordings."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

C=Path(__file__).resolve().parent
sys.path.insert(0,str(C.parent))
from intake import PREV,OLD,K,np,pd
from develop import inputs
from design import meta
from models import fit_predict,scores,CHOICES,threadpool_limits

SPLITS=np.arange(4101,4141)
WIDTHS=[84,168]
MODES=['row','record']


def material(d):
    x=inputs(PREV/'dev.npz',d)
    X=np.stack([x,x])
    with np.load(PREV/'width'/'dev.npz') as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['lengths'][:2],WIDTHS)
        np.testing.assert_array_equal(z['audio'][0],x[:,:,66:118])
        X[1,:,:,66:118]=z['audio'][1]
    y=d.class_id.to_numpy(np.int8)
    tags=np.tile(y,(len(SPLITS),2,1))
    rng=np.random.default_rng(14430)
    for ix in d.groupby('person',sort=True).indices.values():
        for row in tags[:,1]:
            row[ix]=rng.permutation(y[ix])
        assert np.all(np.sort(tags[:,1,ix],axis=1)==np.sort(y[ix]))
    return X.reshape(2,-1,119),tags


def init(x,tags,folds):
    global X,Y,F,LIMIT
    LIMIT=threadpool_limits(limits=1)
    X,Y,F=x,np.repeat(tags,3,axis=2),folds


def job(spec):
    i,m,h,q,b=spec
    x=X[h]
    y=Y[i,q]
    p=np.full(len(y),-1,np.int8)
    t=np.full(3,np.nan)
    for f in range(3):
        tr,te=np.flatnonzero(F[i,m]!=f),np.flatnonzero(F[i,m]==f)
        assert len(tr)==1164 and len(te)==582
        if m==1:
            assert not np.intersect1d(tr//3,te//3).size
        training,p[te]=fit_predict(CHOICES[b],SPLITS[i]+1000,x[tr],y[tr],x[te])
        t[f]=scores(y[tr],training,K)[0]
    return spec,p,t


def run(jobs):
    d=meta('dev')
    x,tags=material(d)
    folds=np.empty((len(SPLITS),2,3*len(d)),np.int8)
    shape=(len(SPLITS),2,2,2,len(CHOICES))
    pred=np.full((*shape,3*len(d)),-1,np.int8)
    train=np.full((*shape,3),np.nan)
    for i,s in enumerate(SPLITS):
        with np.load(OLD/'width'/'predictions'/f'random_{s}.npz') as z:
            assert z['split']==s and z['model_seeds'][0]==s+1000
            assert z['methods'][1]=='common_g' and z['modes'].tolist()==MODES
            np.testing.assert_array_equal(z['widths'][:2],WIDTHS)
            np.testing.assert_array_equal(z['record'],d.record)
            folds[i]=z['folds']
            pred[i,:,:,0,0]=z['pred'][:,:2,0,1]
            train[i,:,:,0,0]=z['train_f1'][:,:2,0,1]
    todo=[s for s in np.ndindex(shape) if s[0]==0 or s[3:]!=(0,0)]
    print(len(todo)*3,'new fits incl. 12 replay checks',flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=init,initargs=(x,tags,folds)) as pool:
        for n,(spec,p,t) in enumerate(pool.map(job,todo),1):
            if spec[3:]==(0,0):
                np.testing.assert_array_equal(p,pred[spec])
                np.testing.assert_allclose(t,train[spec],atol=1e-8)
            else:
                pred[spec]=p
                train[spec]=t
            if n%140==0: print(n,len(todo),flush=True)
    assert pred.min()>=0 and np.isfinite(train).all()
    np.savez_compressed(C/'predictions.npz',record=d.record.to_numpy(),folds=folds,split=SPLITS,
                        tags=tags,pred=pred,train_f1=train,widths=WIDTHS,modes=MODES,models=CHOICES)
    print('Saved',pred.shape,'permuted label change',np.mean(tags[:,0]!=tags[:,1]))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--jobs',type=int,default=6)
    run(p.parse_args().jobs)
