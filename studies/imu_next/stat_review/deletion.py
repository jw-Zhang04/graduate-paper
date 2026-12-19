from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
F=P.parent/'generalization_20261212'/'fihi'
sys.path.insert(0,str(F))
from fit import load, CHECK, estimator
from models import scores


def init(data):
    global d,x,h
    d,x,h=data


def predict(job):
    omit,trial,m=job
    a,b=[np.flatnonzero((d.person!=omit)&(d.trial==t)) for t in (trial,3-trial)]
    assert len(a)==len(b)==(300 if omit==0 else 280)
    np.testing.assert_array_equal(d.loc[a,['person','class_id']],d.loc[b,['person','class_id']])
    bb=np.stack([x[m,b][:,::2],h[m,b]])
    ba=bb.copy()
    ba[...,32:]=np.stack([x[m,a][:,::2],h[m,a]])[...,32:]
    q=np.stack([ba,bb]).reshape(-1,336)
    out=[]
    for seed in CHECK:
        clf=estimator('leaf1',seed).fit(x[m,a,1],d.class_id.to_numpy()[a])
        out.append(clf.predict(q).reshape(2,2,len(b),2))
    return job,b,np.array(out,np.int8)


def effect(y,p):
    f=scores(np.repeat(y,2),p.reshape(*p.shape[:-2],-1),20)[...,0]
    g=f[0]-f[1]
    return g[:,0,1]-g[:,0,0]-g[:,1,1]+g[:,1,0]


if __name__=='__main__':
    data=load()
    d=data[0]
    with np.load(F/'movement.npz') as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['seeds'],CHECK)
        base=z['pred'][[2,1]].transpose(1,3,0,2,4,5)
    y=d.class_id.to_numpy()
    full=effect(y,base)
    np.testing.assert_allclose(full.mean(),-15.15450075,atol=1e-7)
    out=np.full((16,*base.shape),-1,np.int8)
    with ProcessPoolExecutor(max_workers=6,initializer=init,initargs=(data,)) as pool:
        for (i,t,m),b,p in pool.map(predict,product(range(16),(1,2),(0,1))):
            out[i,m][:,:,:,b]=p
            if t==2 and m==1: print('omission',i,flush=True)
            if i==0 and t==2 and m==1: np.testing.assert_array_equal(out[0],base)
    rows=[]
    for i in range(1,16):
        keep=d.person.to_numpy()!=i
        assert (out[i][...,~keep,:]==-1).all()
        fixed=effect(y[keep],base[...,keep,:])
        fit=effect(y[keep],out[i][...,keep,:])
        rows.extend(zip([i]*len(CHECK),CHECK,full,fixed,fit,fit-fixed))
    df=pd.DataFrame(rows,columns='omit seed full fixed refit refit_minus_fixed'.split())
    df.to_csv(P/'delete_seeds.csv',index=False)
    avg=df.drop(columns='seed').groupby('omit').mean()
    avg.to_csv(P/'delete.csv')
    print(avg.round(3))
    print('jackknife',avg.std(ddof=0)*np.sqrt(14))
