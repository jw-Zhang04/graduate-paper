"""Hold training window and label budgets constant while varying people and recordings."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

B=Path(__file__).resolve().parent
sys.path.insert(0,str(B.parent/'sampling'))
from refit import DATASETS,K,sources,np,pd
from intake import HERE
from develop import training
from models import estimator,threadpool_limits

NAMES=['A','B','C','D','E']
SEEDS=np.arange(9301,9331)


def materials(name):
    d,x,t,tx=sources(name)
    if name=='extra':
        _,_,d,x=training()
        t=pd.concat([d[t.columns],t],ignore_index=True)
        tx=np.concatenate([x,tx])
    return d,x,t,tx


def draw_block(d,f,rng,k):
    # All indices refer to the training pool, after reserving the complete outer fold.
    held=d.fold.to_numpy()==f
    groups=[]
    for c in range(k):
        by_user=d[(~held)&(d.class_id==c)].groupby('person',sort=True).groups
        eligible=[np.array(ix) for ix in by_user.values() if len(ix)>=3]
        assert len(eligible)>=3
        for j in rng.permutation(len(eligible))[:3*(len(eligible)//3)]:
            groups.append(rng.choice(eligible[j],3,replace=False))
    rec=np.array(groups).reshape(-1,3,3)
    g=len(rec)
    pos=np.arange(3)
    all_rows=3*rec[:,:,:,None]+pos
    # Each permutation chooses one of the nine recordings. For each position,
    # partition them into three sets; every recording is used once at that position.
    order=np.array([[rng.permutation(ids) for _ in pos] for ids in rec.reshape(g,9)])
    draw=[]
    for i in pos:
        a=all_rows[:,i]
        b=all_rows[:,:,i]
        c=3*rec[:,:,(i+pos)%3]+pos
        random=3*order[:,:,3*i:3*i+3].transpose(0,2,1)+pos
        draw.append(np.stack([a,b,c,random]).reshape(4,g,9))
    draw=np.stack(draw)
    # Every block of three seeds uses the exact same original 27 rows under all four policies.
    union=np.sort(draw.transpose(1,2,0,3).reshape(4,g,27),axis=2)
    ref=np.sort(all_rows.reshape(g,27),axis=1)
    assert np.all(union==ref[None]) and (np.diff(ref,axis=1)>0).all()
    assert (draw%3==np.tile(pos,3)).all()
    assert np.all(d.person.to_numpy()[draw[:,1]//3]==d.person.to_numpy()[draw[:,2]//3])
    labels=d.class_id.to_numpy()[draw//3]
    assert (labels==labels[0,0,:,0][None,None,:,None]).all()
    assert not held[draw//3].any()
    plans=[a.reshape(3,-1) for a in draw.transpose(1,0,2,3)]
    plans.append(np.tile(all_rows.reshape(-1),(3,1)))
    return plans


def plans_for(name,d,t):
    idx=DATASETS.index('utd' if name=='center' else name)
    rng=np.random.default_rng(14432+idx)
    plans={}; audit=[]
    for f in np.unique(t.fold):
        who=t.person.to_numpy()[t.fold==f]
        blocks=[draw_block(d,f,rng,K[name]) for _ in range(len(SEEDS)//3)]
        for a,key in enumerate(NAMES):
            ids=np.vstack([b[a] for b in blocks])
            plans[f,a]=ids
            user=d.person.to_numpy()[ids//3]
            assert not np.isin(user,who).any()
            for j,row in enumerate(ids):
                y=d.class_id.to_numpy()[row//3]
                pairs=len(np.unique(np.column_stack([user[j],y]),axis=0))
                audit.append([f,SEEDS[j],key,len(np.unique(user[j])),pairs,len(np.unique(row//3)),len(row),
                              len(np.unique(y)),int((t.fold==f).sum())])
    frame=pd.DataFrame(audit,columns='fold seed method people person_class recordings windows classes test_records'.split())
    assert frame.classes.eq(K[name]).all()
    frame.to_csv(B/(name+'_support.csv'),index=False)
    arrays={f'{NAMES[a]}_{int(f)}':ids for (f,a),ids in plans.items()}
    if name=='center':
        with np.load(B/'utd_rows.npz') as z:
            for key,ids in arrays.items(): np.testing.assert_array_equal(ids,z[key])
    else:
        np.savez_compressed(B/(name+'_rows.npz'),seeds=SEEDS,**arrays)
    return plans


def init(d,x,t,tx,plans):
    global Y,X,TX,TEST,PLANS,LIMIT
    LIMIT=threadpool_limits(limits=1)
    Y=d.class_id.to_numpy()
    X=x.reshape(-1,x.shape[-1])
    TX=tx
    TEST=t.fold.to_numpy()
    PLANS=plans


def train(spec):
    f,j=spec
    z=TX[TEST==f].reshape(-1,TX.shape[-1])
    result=[]
    for a in range(len(NAMES)):
        r=PLANS[f,a][j]
        model=estimator('leaf1',SEEDS[j]).fit(X[r],Y[r//3])
        result.append(model.predict(z).reshape(-1,3))
    return spec,np.stack(result)


def run(name,n):
    d,x,t,tx=materials(name)
    plans=plans_for(name,d,t)
    jobs=list(product(np.unique(t.fold),range(len(SEEDS))))
    print(name,len(jobs)*len(NAMES),'fits',len(d),'available',len(t),'OOF targets',flush=True)
    pred=np.full((len(NAMES),len(SEEDS),len(t),3),-1,np.int8)
    with ProcessPoolExecutor(max_workers=n,initializer=init,initargs=(d,x,t,tx,plans)) as pool:
        for q,((f,j),p) in enumerate(pool.map(train,jobs),1):
            target=pred[:,j]
            test=t.fold.to_numpy()==f
            assert (target[:,test]==-1).all()
            target[:,test]=p
            if q%60==0: print(name,q*len(NAMES),flush=True)
    assert pred.min()>=0 and pred.max()<K[name]
    np.savez_compressed(B/(name+'_pred.npz'),pred=pred,record=t.record.to_numpy(),fold=t.fold.to_numpy(),
                        person=t.person.to_numpy(),methods=NAMES,seeds=SEEDS)


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('source',choices=DATASETS+['all'])
    arg.add_argument('--jobs',type=int,default=6)
    opts=arg.parse_args()
    for name in DATASETS if opts.source=='all' else [opts.source]:
        run(name,opts.jobs)
