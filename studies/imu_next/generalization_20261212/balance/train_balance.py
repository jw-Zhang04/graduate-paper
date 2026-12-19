"""Keep actor marginals, class marginals and trial positions fixed, vary actor-class coverage."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'sampling'))
from refit import K,sources,np,pd
from models import estimator,threadpool_limits

SEEDS=np.arange(9401,9443)
METHODS=['shared_pair','fixed_pairs','mixed_pairs','all_six']
SOURCES=['usc','utd','center']


def pool(name,d,f):
    # A subject needs three consecutive trial IDs for every class of this dataset.
    raw=d.loc[d.fold!=f,['person','class_id','trial']].copy()
    tr=raw.groupby('person').size()
    who=tr[tr==3*K[name]].index.to_numpy()
    assert len(who)>=6
    y=raw[raw.person.isin(who)].sort_values(['person','class_id','trial'])
    assert not y.duplicated().any()
    lookup=y.index.to_numpy().reshape(len(who),K[name],3)
    assert (d.trial.to_numpy()[lookup]==np.arange(1,4)).all()
    assert (d.class_id.to_numpy()[lookup]==np.arange(K[name])[None,:,None]).all()
    return who,lookup


def make_round(rng,table,k):
    # table[actor, class, trial] -> original recording row. Within every class,
    # order the six slots by trial number, then by position in the two-person pair.
    trial=np.repeat(np.arange(3),2)
    idx=np.full((4,3,k,6),-1,int)
    pair=rng.permutation(6).reshape(3,2)
    strata=[np.arange(k)] if k==12 else [np.arange(21),np.arange(21,k)]
    for side in strata:
        for triple in rng.permutation(side).reshape(-1,3):
            mixed=rng.permutation(6).reshape(3,2)
            order=rng.permutation(6)
            for j,c in enumerate(triple):
                for t in range(3):
                    a=(j+t)%3
                    ids=np.stack([np.tile(pair[t],3),np.tile(pair[a],3),np.tile(mixed[a],3),
                                  np.roll(order,2*a)])
                    idx[:,t,c]=table[ids,c,trial[None,:]]
    assert (idx>=0).all()
    return (3*idx[:,:,:, :,None]+np.arange(3)).reshape(4,3,k*18)


def assignment(name,d):
    k=K[name]
    rng=np.random.default_rng(14440 if k==12 else 14441)
    batches=[]
    for f in sorted(d.fold.unique()):
        who,table=pool(name,d,f)
        cycle=np.resize(rng.permutation(len(who)),14*6).reshape(14,6)
        rounds=[]
        for actors in cycle:
            assert len(np.unique(actors))==6
            plan=make_round(rng,table[actors],k)
            expected=np.sort((3*table[actors,:,:,None]+np.arange(3)).ravel())
            assert np.all(np.sort(plan.reshape(4,-1),axis=1)==expected)
            rounds.append(plan)
        draws=np.concatenate(rounds,axis=1)
        assert (d.fold.to_numpy()[draws//3]!=f).all()
        per=d.person.to_numpy()[draws//3]
        np.testing.assert_array_equal(np.sort(per[1],axis=1),np.sort(per[3],axis=1))
        np.testing.assert_array_equal(np.sort(per[2],axis=1),np.sort(per[3],axis=1))
        assert np.all(d.class_id.to_numpy()[draws//3]==np.repeat(np.arange(k),18))
        assert np.all(d.trial.to_numpy()[draws//3]==np.tile(np.repeat(np.arange(1,4),6),k))
        assert np.all(draws%3==np.tile(np.arange(3),k*6))
        batches.append(draws)
    z=np.stack(batches)
    if name=='center':
        with np.load(O/'utd_rows.npz') as a: np.testing.assert_array_equal(a['rows'],z)
    else:
        np.savez_compressed(O/(name+'_rows.npz'),rows=z,methods=METHODS,seeds=SEEDS,record=d.record.to_numpy())
    return z


def init(x,y,tx,fold,rows):
    global X,Y,TEST,TX,ROWS,LIMIT
    LIMIT=threadpool_limits(limits=1)
    X=x.reshape(-1,64)
    Y=y
    TX=tx
    TEST=fold
    ROWS=rows


def job(spec):
    f,j=spec
    z=TX[TEST==f].reshape(-1,64)
    out=[]
    for ix in ROWS[f,:,j]:
        est=estimator('leaf1',SEEDS[j]).fit(X[ix],Y[ix//3])
        out.append(est.predict(z).reshape(-1,3))
    return spec,np.stack(out)


def run(name,workers):
    d,x,t,tx=sources(name)
    rows=assignment(name,d)
    te=pd.concat([d,t],ignore_index=True)
    tx=np.concatenate([x,tx])
    folds=te.fold.to_numpy()
    np.testing.assert_array_equal(np.unique(folds),np.arange(len(rows)))
    assert te.groupby('person').fold.nunique().max()==1
    p=np.full((len(METHODS),len(SEEDS),len(te),3),-1,np.int8)
    args=(x,d.class_id.to_numpy(),tx,folds,rows)
    specs=list(product(range(len(rows)),range(len(SEEDS))))
    print(name,len(specs)*len(METHODS),'fits',rows.shape,flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=args) as executor:
        for i,((f,j),q) in enumerate(executor.map(job,specs,chunksize=2),1):
            target=p[:,j]
            assert (target[:,folds==f]==-1).all()
            target[:,folds==f]=q
            if i%84==0: print(name,i*len(METHODS),flush=True)
    assert p.min()>=0 and p.max()<K[name]
    np.savez_compressed(O/(name+'_pred.npz'),methods=METHODS,seeds=SEEDS,record=te.record.to_numpy(),
                        person=te.person.to_numpy(),fold=folds,pred=p)


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('dataset',choices=SOURCES+['all'])
    a.add_argument('--jobs',type=int,default=6)
    opts=a.parse_args()
    for name in SOURCES if opts.dataset=='all' else [opts.dataset]:
        run(name,opts.jobs)
