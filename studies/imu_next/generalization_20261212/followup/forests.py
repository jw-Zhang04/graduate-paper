"""Use every train window exactly once per allocation. Match all 128 tree random states."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
import argparse

from sample import F,np,pd,DEST
from intake import HERE,K
from develop import training,inputs
from models import window_ids,estimator,threadpool_limits

SEEDS=np.arange(8201,8231)
ARMS=('all','single','random','spread')
SIZES=(43,43,42)


def allocate(d):
    groups=np.stack(list(d.groupby(['person','class_id']).indices.values()))
    assert groups.shape==(len(d)//3,3)
    a=np.empty((len(SEEDS),3,3,len(d)),np.int32)
    rng=np.random.default_rng(14423)
    # 3 training policies x 3 disjoint parts x (3 windows per person-class group)
    for j in range(0,len(SEEDS),3):
        one=np.stack([rng.permutation(g) for g in groups])
        random=np.stack([[rng.permutation(g) for s in range(3)] for g in groups])
        latin=np.stack([rng.permutation(g) for g in groups])
        for k in range(3):
            for part in range(3):
                q=(part+k)%3
                a[j+k,0,part]=window_ids(one[:,q])
                a[j+k,1,part]=(3*random[:,:,q]+np.arange(3)).ravel()
                a[j+k,2,part]=(3*np.roll(latin,q,axis=1)+np.arange(3)).ravel()
    assert np.all(np.sort(a.reshape(-1,len(d)*3),axis=1)==np.arange(len(d)*3))
    for m in range(3):
        repeat=np.bincount(a[:,m,2].ravel(),minlength=len(d)*3)
        assert np.all(repeat==10)
    for field in ['person','class_id','fold']:
        u=d[field].to_numpy()[a//3]
        assert np.all(u==u[:,0:1])
    assert np.array_equal(a%3,np.broadcast_to(np.arange(len(d))%3,a.shape))
    return a


def get_data(which):
    if which=='usc':
        from usc.prepare_usc import read
        tr,x,te,tx,_=read()
        return tr,x[0],te[['person','fold','record']],tx[0],12
    tr,x,_,_=training()
    table,path=(HERE/'fresh.csv',DEST.parent/'fresh'/'features.npz') if which=='first' else (F/'test.csv',DEST/'features.npz')
    te=pd.read_csv(table,usecols=['person','fold','record'])
    return tr,x,te,inputs(path,te),K


def init(data,parts):
    global X,D,TEST,Z,KDS,PART,LIMIT
    LIMIT=threadpool_limits(limits=1)
    D,base,TEST,Z,KDS=data
    X=base.reshape(-1,base.shape[-1])
    PART=parts


def run_one(spec):
    fold,j=spec
    tr=D.fold.to_numpy()!=fold
    ti=np.flatnonzero(TEST.fold.to_numpy()==fold)
    assert len(ti)>0 and set(D.person[tr]).isdisjoint(TEST.person.iloc[ti])
    full=window_ids(np.flatnonzero(tr))
    xx=Z[ti].reshape(-1,X.shape[-1])
    y=D.class_id.to_numpy()[full//3]
    reference=np.random.RandomState(SEEDS[j]).randint(np.iinfo(np.int32).max,size=128)
    p=np.empty((len(ARMS),len(ti),3),np.int8)
    stats=[]
    for m in np.roll(np.arange(len(ARMS)),j%len(ARMS)):
        method=ARMS[m]
        proba=np.zeros((len(xx),KDS))
        rng=np.random.RandomState(SEEDS[j])
        budgets=SIZES if m else (128,)
        randoms=[]; total_nodes=0; seconds=0.; cost=0; active=[]; orders=[]
        for b,n in enumerate(budgets):
            if m:
                block=PART[j,m-1,b]
                ids=block[tr[block//3]]
            else:
                ids=full
            labels=D.class_id.to_numpy()[ids//3]
            assert np.array_equal(np.bincount(labels,minlength=KDS)*len(budgets),np.bincount(y,minlength=KDS))
            model=estimator('leaf1',SEEDS[j]).set_params(n_estimators=n,random_state=rng)
            train=X[ids]
            start=perf_counter()
            model.fit(train,labels)
            seconds+=perf_counter()-start
            proba[:,model.classes_]+=n*model.predict_proba(xx)
            total_nodes+=sum(e.tree_.node_count for e in model.estimators_)
            randoms.extend(e.random_state for e in model.estimators_)
            orders.extend(ids)
            cost+=n*len(ids)
            active.append(len(np.unique(ids//3)))
        np.testing.assert_array_equal(reference,randoms)
        np.testing.assert_array_equal(np.sort(orders),full)
        np.testing.assert_allclose(proba.sum(1),128,atol=1e-8)
        p[m]=proba.argmax(1).reshape(-1,3)
        stats.append([fold,SEEDS[j],method,len(full),len(ti),cost,np.mean(active),total_nodes,seconds])
    return ti,j,p,stats


def fit(which,workers):
    data=get_data(which)
    parts=allocate(data[0])
    te=data[2]
    assignments=list(product(sorted(te.fold.unique()),range(len(SEEDS))))
    result=np.full((len(ARMS),len(SEEDS),len(te),3),-1,np.int8)
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(data,parts)) as pool:
        for i,(ix,j,p,summary) in enumerate(pool.map(run_one,assignments),1):
            view=result[:,j]
            assert (view[:,ix]==-1).all()
            view[:,ix]=p
            rows.extend(summary)
            if i%30==0: print(which,i,len(assignments),flush=True)
    assert result.min()>=0
    np.savez_compressed(F/f'{which}_budget.npz',pred=result,seeds=SEEDS,models=ARMS,rows=parts,record=te.record.to_numpy())
    pd.DataFrame(rows,columns='fold seed model distinct_windows tested_records tree_rows records_per_block nodes seconds'.split()).to_csv(
        F/f'{which}_costs.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('which',choices=['first','second','usc'])
    a.add_argument('--jobs',type=int,default=5)
    args=a.parse_args()
    fit(args.which,args.jobs)
