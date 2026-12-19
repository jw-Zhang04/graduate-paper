"""Fixed-model predictions for completely unseen people and separate known-recording probes."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
from allocation import F,METHODS,POLICIES,SEEDS,K,np,pd
from fetch import CACHE
sys.path.insert(0,str(F.parent))
from models import estimator,threadpool_limits

CHECK=np.arange(9701,9731)


def load():
    d=pd.read_csv(F/'records.csv')
    with np.load(CACHE/'features.npz') as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['keys'],d[['person','class_id','trial']].to_numpy())
        a,b,c,h=[z[v] for v in ('raw','center','sound','shift')]
    assert len(d)==600 and d.eligible.eq(1).all()
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(c).all() and np.isfinite(h).all()
    full=np.stack([np.concatenate([v,c],axis=2) for v in (a,b)])
    changed=np.stack([np.concatenate([v[:,[0,2]],h],axis=2) for v in (a,b)])
    assert full.shape==(2,len(d),3,336) and changed.shape==(2,len(d),2,336)
    np.testing.assert_array_equal(full[:,:,[0,2],:32],changed[:,:,:,:32])
    return d,full,changed


def setup(x,y,person,plan,perm):
    global X,Y,WHO,PLAN,PERM,LIMIT
    LIMIT=threadpool_limits(1)
    X=x
    Y=y
    WHO=person
    PLAN=plan
    PERM=perm


def predict(spec):
    f,s=spec
    test=WHO==f+1
    p=[]
    for k,index in enumerate([0,1,2,0,1,1]):
        ix=PLAN[f,index,s]
        assert not test[ix].any() and len(np.unique(ix))==len(ix)
        z=X[:,:,:32] if k in (3,4) else X
        labels=PERM[f,s] if k==5 else Y[ix]
        train=z[ix].reshape(-1,z.shape[-1])
        clf=estimator('leaf1',SEEDS[s]).fit(train,np.repeat(labels,3))
        pred=clf.predict(z[test].reshape(-1,z.shape[-1]))
        p.append(pred.reshape(-1,3))
    return spec,np.stack(p)


def generalization(jobs):
    d,x,_=load()
    with np.load(F/'assignment.npz') as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['policies'],POLICIES)
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        plan,perm=z['rows'],z['shuffled']
    actor=d.person.to_numpy()
    pred=np.full((6,len(SEEDS),len(d),3),-1,np.int8)
    args=(x[0],d.class_id.to_numpy(),actor,plan,perm)
    specs=list(product(range(15),range(len(SEEDS))))
    with ProcessPoolExecutor(max_workers=jobs,initializer=setup,initargs=args) as pool:
        for i,((f,s),p) in enumerate(pool.map(predict,specs,chunksize=2),1):
            assert (pred[:,s][:,actor==f+1]==-1).all()
            pred[:,s][:,actor==f+1]=p
            if i%70==0: print(i*6,'held person fits',flush=True)
    assert pred.min()>=0 and pred.max()<K
    np.savez_compressed(F/'predictions.npz',record=d.record.to_numpy(),seeds=SEEDS,
                        methods=METHODS,person=actor,pred=pred)


def prepare_move(y,x,h,trial,donor):
    global X,Y,H,TRIAL,DONOR,LIMIT
    LIMIT=threadpool_limits(1)
    X=x
    H=h
    Y=y
    TRIAL=trial
    DONOR=donor


def move(spec):
    mode,s,trial=spec
    z=X[mode]
    idx=TRIAL==trial
    assert idx.sum()==300 and (np.bincount(Y[idx])==15).all()
    clf=estimator('leaf1',CHECK[s]).fit(z[idx,1],Y[idx])
    t=clf.predict(z[idx,1])
    inputs=np.stack([z[:,[0,2]],H[mode]])
    pred=clf.predict(inputs.reshape(-1,z.shape[-1])).reshape(2,len(Y),2)
    # BA uses exactly the same B motions as BB, paired with A's sound on
    # the same side. This diagnostic never contributes to a selection.
    src=DONOR[~idx]
    assert idx[src].all() and np.array_equal(Y[src],Y[~idx])
    swapped=inputs[:,~idx].copy()
    swapped[...,32:]=inputs[:,src,:,32:]
    np.testing.assert_array_equal(swapped[...,:32],inputs[:,~idx,:,:32])
    ba=clf.predict(swapped.reshape(-1,z.shape[-1])).reshape(2,len(src),2)
    return spec,pred,t,ba


def match_trials(d):
    keys=d[['person','class_id','trial']]
    ix=pd.MultiIndex.from_frame(keys)
    assert ix.is_unique and d.trial.isin([1,2]).all()
    other=pd.MultiIndex.from_frame(keys.assign(trial=3-d.trial))
    donor=ix.get_indexer(other)
    assert (donor>=0).all() and np.array_equal(donor[donor],np.arange(len(d)))
    return donor


def movement(jobs):
    d,x,h=load()
    trial=d.trial.to_numpy()
    donor=match_trials(d)
    pred=np.full((3,2,2,len(CHECK),len(d),2),-1,np.int8)
    training=np.full((2,len(CHECK),len(d)),-1,np.int8)
    args=(d.class_id.to_numpy(),x,h,trial,donor)
    tasks=list(product(range(2),range(len(CHECK)),[1,2]))
    with ProcessPoolExecutor(max_workers=jobs,initializer=prepare_move,initargs=args) as pool:
        for (m,s,t),p,tr,ba in pool.map(move,tasks,chunksize=2):
            training[m,s,trial==t]=tr
            for role,mask in enumerate([trial==t,trial!=t]):
                dest=pred[role,m,:,s]
                assert (dest[:,mask]==-1).all()
                dest[:,mask]=p[:,mask]
            dest=pred[2,m,:,s]
            assert (dest[:,trial!=t]==-1).all()
            dest[:,trial!=t]=ba
    assert pred.min()>=0 and pred.max()<K and training.min()>=0
    print(len(tasks),'known-user models',flush=True)
    np.savez_compressed(F/'movement.npz',record=d.record.to_numpy(),trial=trial,seeds=CHECK,
                        roles=['AA','BB','BA'],donor=d.record.to_numpy()[donor],
                        representations=['raw','center'],
                        positions=['original','moved'],pred=pred,training=training)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('task',choices=['generalization','movement','all'])
    parser.add_argument('--jobs',type=int,default=6)
    opt=parser.parse_args()
    if opt.task in ('generalization','all'): generalization(opt.jobs)
    if opt.task in ('movement','all'): movement(opt.jobs)
