"""Delete each actor in turn and refill that actor's six-person training slots."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
METHOD=['mixed_pairs','all_six']


def build(name,d,te):
    with np.load(O/(name+'_rows.npz')) as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['methods'][2:],METHOD)
        np.testing.assert_array_equal(z['seeds'],np.arange(9401,9443))
        plans=z['rows'][:,2:]
    actors=d.person.to_numpy()
    labels=d.class_id.to_numpy()
    trials=d.trial.to_numpy()
    fold=d.fold.to_numpy()
    k=len(np.unique(labels))
    lookup=np.full((actors.max()+1,k,4),-1,int)
    lookup[actors,labels,trials]=np.arange(len(d))
    assert (lookup[actors,labels,trials]==np.arange(len(d))).all()
    ops=[]; batches=[]
    for f,plans_f in enumerate(plans):
        test=te[te.fold==f]
        eligible=np.where((lookup[:,:,1:]>=0).all(axis=(1,2)))[0]
        eligible=np.setdiff1d(eligible,test.person.unique())
        assert len(eligible)>6 and np.all(fold[lookup[eligible,:,1:]]!=f)
        for r in range(14):
            block=plans_f[:,3*r:3*r+3]
            base=block//3
            members=np.unique(actors[base])
            pool=np.setdiff1d(eligible,members)
            assert len(members)==6 and len(pool)==len(eligible)-6
            for removed in members:
                rng=np.random.default_rng([14451,int(name=='utd'),f,r,int(removed)])
                donor=int(rng.choice(pool))
                selected=actors[base]==removed
                assert np.all(selected.sum(2)==k*3)
                replace=lookup[donor,labels[base],trials[base]]
                v=np.where(selected,replace,base)
                assert np.all(v>=0) and (fold[v]!=f).all()
                assert np.all(actors[v]!=removed) and not np.isin(actors[v],test.person).any()
                assert np.all(labels[v]==labels[base]) and np.all(trials[v]==trials[base])
                rows=3*v+block%3
                assert (np.sort(rows[0].ravel())==np.sort(rows[1].ravel())).all()
                assert np.unique(rows[0]).size==rows[0].size
                ops.append([f,r,removed,donor,len(pool),len(test)])
                batches.append(rows)
    return pd.DataFrame(ops,columns='fold rotation removed donor candidates tests'.split()),np.stack(batches)


def init(x,y,target,fold,plans):
    global X,Y,TX,FOLD,ROW,LIMIT
    import sys
    sys.path.insert(0,str(O.parent))
    from threadpoolctl import threadpool_limits
    LIMIT=threadpool_limits(1)
    X=x.reshape(-1,x.shape[-1])
    Y=np.repeat(y,3)
    TX=target
    FOLD=fold
    ROW=plans


def job(spec):
    from models import estimator
    i,f,r=spec
    target=TX[FOLD==f].reshape(-1,X.shape[1])
    p=np.empty((2,3,len(target)//3,3),np.int8)
    for a in range(2):
        for j,ix in enumerate(ROW[i,a]):
            model=estimator('leaf1',9401+3*r+j).fit(X[ix],Y[ix])
            p[a,j]=model.predict(target).reshape(-1,3)
    return i,p


def train(name,jobs):
    from train_balance import sources
    d,x,te,tx=sources(name)
    choices,plans=build(name,d,te)
    seq=list(choices[['fold','rotation']].itertuples(name=None))
    print(name,len(seq),'swaps',len(seq)*6,'fits',flush=True)
    args=(x,d.class_id.to_numpy(),tx,te.fold.to_numpy(),plans)
    out=np.full((len(seq),2,3,int(choices.tests.max()),3),-1,np.int8)
    with ProcessPoolExecutor(max_workers=jobs,initializer=init,initargs=args) as workers:
        for count,(i,p) in enumerate(workers.map(job,seq,chunksize=2),1):
            assert p.shape[2]==choices.tests.iat[i]
            out[i,:,:,:p.shape[2]]=p
            if count%140==0: print(name,count*6,'fits',flush=True)
    choices.to_csv(O/(name+'_swaps.csv'),index=False)
    np.savez_compressed(O/(name+'_swaps.npz'),ops=choices.to_numpy(),record=te.record.to_numpy(),
                        pred=out,methods=METHOD,rows=plans)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--jobs',type=int,default=6)
    args=p.parse_args()
    for name in ['usc','utd']: train(name,args.jobs)
