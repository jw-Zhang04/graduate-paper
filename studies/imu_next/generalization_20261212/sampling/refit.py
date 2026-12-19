"""Train at five fixed recording budgets on held-out people. Save individual tree votes."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from events import S,ROOT,np,pd
from intake import HERE,PREV
from design import meta
from develop import inputs
from models import estimator,threadpool_limits,matched_rows,FINAL
from usc.prepare_usc import read

POLICY=['single','two','spread','random','all']
DATASETS=['extra','usc','utd','center']
K={'extra':15,'usc':12,'utd':27,'center':27}


def sources(name):
    if name=='extra':
        d=meta('dev')
        x=inputs(PREV/'dev.npz',d)
        parts=[]
        for folder,file in [('fresh',HERE/'fresh.csv'),('followup',HERE/'followup'/'test.csv')]:
            t=pd.read_csv(file,usecols=['record','person','fold'])
            parts.append((t,inputs(ROOT/folder/'features.npz',t)))
        return d,x,pd.concat([p[0] for p in parts],ignore_index=True),np.concatenate([p[1] for p in parts])
    if name=='usc':
        d,x,te,tx,_=read()
        return d,x[0],te,tx[0]
    table=pd.read_csv(S/'events.csv')
    with np.load(ROOT/'utd_events.npz') as z:
        np.testing.assert_array_equal(z['record'],table.record)
        x=z['x'][int(name=='center')]
    tr=table.part.eq('dev')
    return (table[tr].reset_index(drop=True),x[tr],table[~tr].reset_index(drop=True),x[~tr])


def rows_for_policy(d):
    base=matched_rows(d)
    groups=np.stack(list(d.groupby(['person','class_id'],sort=True).indices.values()))
    n=len(groups)
    loc=np.arange(3)
    rng=np.random.default_rng(14431)
    two=[]; random=[]
    for _ in range(len(FINAL)//3):
        order=np.array([rng.permutation(g) for g in groups])
        solo=rng.integers(0,3,n)
        idx=(solo[:,None]==loc).astype(int)
        any_group=np.array([[rng.permutation(g) for j in loc] for g in groups])
        for turn in loc:
            pair=order[np.arange(n)[:,None],(idx+turn)%3]
            two.append((3*pair+loc).ravel())
            random.append((3*any_group[:,:,turn]+loc).ravel())
    base['two']=np.array(two)
    base['random']=np.array(random)
    for name,a in base.items():
        assert a.shape==base['single'].shape
        np.testing.assert_array_equal(a%3,base['single']%3)
        for key in ('person','class_id','fold'):
            v=d[key].to_numpy()
            np.testing.assert_array_equal(v[a//3],v[base['single']//3])
        assert np.all(np.sort(a.reshape(10,-1),axis=1)==np.arange(3*len(d)))
        if name!='random':
            count=1+np.count_nonzero(np.diff(np.sort(a.reshape(-1,3)//3,axis=1),axis=1),axis=1)
            assert np.all(count==dict(single=1,two=2,spread=3)[name])
    base['all']=np.tile(np.arange(len(d)*3),(len(FINAL),1))
    return base


def init(d,x,t,tx,k,rows):
    global Y,X,TX,ROWS,MASK,CLASSES,LIMIT
    LIMIT=threadpool_limits(limits=1)
    Y=d.class_id.to_numpy()
    X=x.reshape(-1,x.shape[-1])
    TX=tx
    ROWS,CLASSES=rows,k
    MASK={}
    for f in sorted(t.fold.unique()):
        tr=d.fold.to_numpy()!=f
        test=t.fold.to_numpy()==f
        assert len(set(d.person[tr])&set(t.person[test]))==0
        MASK[f]=(tr,test)


def job(spec):
    f,i,j=spec
    tr,test=MASK[f]
    a=ROWS[POLICY[i]][j]
    a=a[tr[a//3]]
    assert len(a)==tr.sum()*(3 if POLICY[i]=='all' else 1)
    model=estimator('leaf1',FINAL[j]).fit(X[a],Y[a//3])
    z=TX[test]
    prob=model.predict_proba(z.reshape(-1,z.shape[-1]))*128
    integer=np.rint(prob)
    # No impure terminal leaves. Saving counts preserves ties exactly.
    np.testing.assert_allclose(prob,integer,atol=1e-9,rtol=0)
    v=np.zeros((len(z),3,CLASSES),np.uint8)
    v[:,:,model.classes_.astype(int)]=integer.reshape(len(z),3,-1)
    assert (v.sum(-1)==128).all()
    return spec,v


def replay(name,v):
    for label,a,b,file,part in [
        ('extra',0,500,HERE/'pred_unseen.npz',None),
        ('extra',500,840,HERE/'followup'/'repeat.npz',None),
        ('usc',0,330,HERE/'usc'/'main_predictions.npz',1)]:
        if name!=label: continue
        with np.load(file) as z:
            np.testing.assert_array_equal(z['seeds'],FINAL)
            p=z['pred'] if part is None else z['pred'][part]
            for method,old in [('single','single'),('spread','spread'),('all','leaf1')]:
                np.testing.assert_array_equal(v[POLICY.index(method),:,a:b].argmax(-1),
                                              p[z['methods'].tolist().index(old)])
        print('matched predictions',file.name,3*len(FINAL)*(b-a)*3,flush=True)


def run(name,workers):
    d,x,t,tx=sources(name)
    rows=rows_for_policy(d)
    folds=sorted(t.fold.unique())
    specs=list(product(folds,range(len(POLICY)),range(len(FINAL))))
    print(name,len(d),len(t),len(specs),'fits',flush=True)
    votes=np.zeros((len(POLICY),len(FINAL),len(t),3,K[name]),np.uint8)
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(d,x,t,tx,K[name],rows)) as pool:
        for n,((f,i,j),z) in enumerate(pool.map(job,specs,chunksize=3),1):
            votes[i,j,t.fold.to_numpy()==f]=z
            if n%450==0: print(name,n,flush=True)
    assert (votes.sum(-1)==128).all()
    replay(name,votes)
    np.savez_compressed(S/(name+'_pred.npz'),record=t.record.to_numpy(),person=t.person.to_numpy(),
                       fold=t.fold.to_numpy(),seeds=FINAL,train_record=d.record.to_numpy(),methods=POLICY,
                       votes=votes,**rows)


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('source',choices=DATASETS+['all'])
    arg.add_argument('--jobs',type=int,default=6)
    opt=arg.parse_args()
    for name in DATASETS if opt.source=='all' else [opt.source]:
        run(name,opt.jobs)
