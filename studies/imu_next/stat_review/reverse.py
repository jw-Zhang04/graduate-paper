"""Change acoustic exposure in training while keeping the paired test inputs fixed."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
M=P.parent/'partial_choice_20261212'
sys.path.insert(0,str(M))
from design import meta,plan,SEEDS,PRIVATE
from fit import forest

def setup():
    global x,shift,y,groups
    d=meta('dev')
    y=d.class_id.to_numpy()
    groups=plan(d)[0]
    ref=pd.read_csv(M/'roles.csv').query('direction==0')
    np.testing.assert_array_equal(d.record.to_numpy()[groups].reshape(-1,3),ref[['A','B','C']])
    for col in ('person','class_id'):
        assert (np.ptp(d[col].to_numpy()[groups],axis=2)==0).all()
    for j in range(3):
        np.testing.assert_array_equal(np.sort(groups[:,:,j].ravel()),np.arange(582))
    cache=M.parents[4]/'data'/'ExtraSensory_intake'/PRIVATE
    with np.load(cache/'dev.npz') as z,np.load(cache/'width'/'dev.npz') as w:
        for src in (z,w):
            np.testing.assert_array_equal(src['record'],d.record)
        np.testing.assert_array_equal(w['lengths'][:2],[84,168])
        np.testing.assert_array_equal(w['audio'][0],z['natural'])
        x=np.empty((2,2,len(d),3,119),np.float32)
        x[...,:66]=z['acc'][:,:2].transpose(1,0,2,3)
        x[...,66:118]=w['audio'][:2,None]
        x[...,118]=z['latitude'][:,None]
        shift=z['shifts'][:,3]
    assert np.isfinite(x).all() and np.isfinite(shift).all()


def worker(job):
    r,m,width,k=job
    a,b,c=groups[r].T
    assert len(np.unique(groups[r]))==582
    data=x[width,m]
    train=data[c].copy()
    target=data[np.stack([a,b])][:,:,[0,2]]
    tests=[target]
    if not width:
        moved=target.copy()
        moved[...,66:118]=shift[np.stack([a,b])]
        tests.append(moved)
    q=np.stack(tests).reshape(-1,119)
    results=[]
    for donor in [a,b]:
        train[:,1,66:118]=data[donor,1,66:118]
        model=forest(SEEDS[k],1).fit(train.reshape(-1,119),np.repeat(y[c],3))
        results.append(model.predict(q).reshape(len(tests),2,len(c),2))
    return job,np.array(results,dtype=np.int8)


if __name__=='__main__':
    setup()
    out=np.full((2,len(SEEDS),2,2,3,582,2),-1,np.int8)
    jobs=list(product(range(3),range(2),range(2),range(len(SEEDS))))
    with ProcessPoolExecutor(max_workers=7,initializer=setup) as pool:
        for n,((r,m,width,k),p) in enumerate(pool.map(worker,jobs,chunksize=4),1):
            for side in (0,1):
                rows=groups[r,:,side]
                for exposed in (0,1):
                    donor=side if exposed else 1-side
                    dest=out[side,k,m,exposed,2:3] if width else out[side,k,m,exposed,:2]
                    assert (dest[:,rows]==-1).all()
                    dest[:,rows]=p[donor,:,side]
            if n%80==0: print(n*2,'of 960 fits',flush=True)
    assert out.min()>=0
    np.savez_compressed(P/'reverse.npz',pred=out,record=meta('dev').record.to_numpy(),seeds=SEEDS,
                        exposure=['other','own'],conditions=['natural84','shift83','natural168'])
