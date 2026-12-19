"""Independent first-seed integrity check of the cached outer fits and inner pairs."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
F = HERE.parents[1]/'fihi'
CACHE = F.parents[5]/'data'/'FiHi_v2'


def init():
    global X,Y,ACTOR,INNER,OUTER
    with np.load(CACHE/'features.npz') as z:
        ACTOR,Y,TRIAL = z['keys'].T
        X = [np.concatenate([z[m],z['sound']],axis=-1) for m in ('raw','center')]
        keys = np.array(list(product(range(1,16),range(20),[1,2])))
        np.testing.assert_array_equal(z['keys'],keys)
        np.testing.assert_array_equal(z['record'],np.arange(600))
    with np.load(HERE/'inner.npz') as z:
        assert z['seeds'][0]==9801
        INNER = z['pred'][:,:,0]
    with np.load(F/'outer.npz') as z:
        assert z['seeds'][0]==9901
        OUTER = z['pred'][:,0]


def check(job):
    a,m,inner = job
    b = a%15+1 if inner else 0
    train = (ACTOR!=a)&(ACTOR!=b)
    seed = 9801 if inner else 9901
    model = ExtraTreesClassifier(n_estimators=128,class_weight='balanced',criterion='entropy',
                                 max_features='sqrt',random_state=seed,n_jobs=1)
    model.fit(X[m][train].reshape(-1,336),np.repeat(Y[train],3))
    ref = OUTER[m] if not inner else np.where((ACTOR==a)[:,None],INNER[b-1,m],INNER[a-1,m])
    expected = ref[~train]
    assert np.all(expected>=0)
    actual = model.predict(X[m][~train].reshape(-1,336))
    np.testing.assert_array_equal(actual,expected.ravel())
    return a,b,seed,('raw','center')[m],int(train.sum()),len(actual)


if __name__=='__main__':
    jobs = list(product(range(1,16),range(2),[False,True]))
    with ProcessPoolExecutor(max_workers=4, initializer=init) as pool:
        rows = list(pool.map(check,jobs))
    result = pd.DataFrame(rows,columns='first second seed method train_records verified_predictions'.split())
    result.to_csv(HERE/'replay.csv',index=False)
    print(len(result),'fits,',result.verified_predictions.sum(),'predictions reproduced')
