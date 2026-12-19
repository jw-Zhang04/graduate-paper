"""Add realistic equal-budget sampling baselines on the exact earlier six-person sets."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from train_balance import O,SEEDS,sources,K,init,job,np,pd

ARMS=['stratified','quota_random','four']


def allocation(rng,table,regions):
    k=table.shape[1]
    out=np.full((3,3,k,3,2),-1,int)
    for c in range(k):
        for t in range(3):
            out[0,:,c,t]=table[rng.permutation(6).reshape(3,2),c,t]
    for region in regions:
        for triple in rng.permutation(region).reshape(-1,3):
            pairs=np.stack([rng.permutation(6).reshape(3,2) for _ in range(3)])
            groups=rng.permutation(6).reshape(2,3)
            offsets=np.array([[0,0,1],[0,1,1]])[:,rng.permutation(3)]
            for j,c in enumerate(triple):
                for r in range(3):
                    for t in range(3):
                        q=(j+r)%3
                        mixed=groups[np.arange(2),(q+offsets[:,t])%3]
                        out[1,r,c,t]=table[pairs[t,q],c,t]
                        out[2,r,c,t]=table[mixed,c,t]
    assert out.min()>=0
    assert (np.sort(out.reshape(3,-1),axis=1)==np.sort(table.ravel())).all()
    return (3*out[...,None]+np.arange(3)).reshape(3,3,k*18)


def plans(name,d):
    k=K[name]
    actor=d.person.to_numpy()
    lookup=np.full((actor.max()+1,k,3),-1,int)
    lookup[actor,d.class_id,d.trial-1]=np.arange(len(d))
    rng=np.random.default_rng([14461,k])
    with np.load(O/(name+'_rows.npz')) as z:
        orig=z['rows'][:,3]
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        np.testing.assert_array_equal(z['record'],d.record)
    regions=[np.arange(12)] if name=='usc' else [np.arange(21),np.arange(21,27)]
    result=[]
    for f,six in enumerate(orig):
        blocks=[]
        for r in range(14):
            ref=six[3*r:3*r+3]
            members=np.unique(actor[ref//3])
            assert len(members)==6 and (d.fold.to_numpy()[ref//3]!=f).all()
            block=allocation(rng,lookup[members],regions)
            assert np.all(np.sort(block.reshape(3,-1),axis=1)==np.sort(ref.ravel()))
            assert (np.sort(actor[block[1:]//3],axis=2)==np.sort(actor[ref//3],axis=1)).all()
            blocks.append(block)
        result.append(np.concatenate(blocks,axis=1))
    return np.stack(result)


def run(name,jobs):
    d,x,t,tx=sources(name)
    plan=plans(name,d)
    folds=t.fold.to_numpy()
    assert t.groupby('person').fold.nunique().max()==1
    pred=np.full((3,42,len(t),3),-1,np.int8)
    args=x,d.class_id.to_numpy(),tx,folds,plan
    specs=list(product(range(len(plan)),range(42)))
    print(name,len(specs)*3,'additional fits',flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=init,initargs=args) as pool:
        for (f,j),p in pool.map(job,specs,chunksize=2):
            assert not np.isin(d.person.to_numpy()[plan[f,:,j]//3],t.person[t.fold==f]).any()
            assert (pred[:,j][:,folds==f]==-1).all()
            pred[:,j][:,folds==f]=p
    assert pred.min()>=0 and pred.max()<K[name]
    np.savez_compressed(O/(name+'_random.npz'),train_record=d.record.to_numpy(),rows=plan,
                        test_record=t.record.to_numpy(),seeds=SEEDS,methods=ARMS,pred=pred)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--jobs',type=int,default=6)
    opts=parser.parse_args()
    for name in ['usc','utd']: run(name,opts.jobs)
