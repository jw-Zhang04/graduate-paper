"""Fit candidate models outside each target person. Selection is done separately."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations,product
from fit import F,load,np,pd,estimator,threadpool_limits,K

INNER=np.arange(9801,9813)
FINAL=np.arange(9901,9931)
CRITERIA=['A0','A299','B0','B299','D']
NAMES=['raw','center']


def init(d,x,h):
    global X,H,Y,FOLD,TRIAL,LIMIT
    LIMIT=threadpool_limits(1)
    X,H=x,h
    Y=d.class_id.to_numpy()
    FOLD=d.person.to_numpy()-1
    TRIAL=d.trial.to_numpy()


def run(job):
    f,g,m,s,trial=job
    keep=(FOLD!=f)&(FOLD!=g)
    z=X[m]
    if trial==0:
        assert g==-1 and keep.sum()==560
        train=z[keep].reshape(-1,336)
        labels=np.repeat(Y[keep],3)
        inputs=z[~keep]
        seed=FINAL[s]
    else:
        tr=keep&(TRIAL==trial)
        assert tr.sum()==(280 if g<0 else 260)
        labels=Y[tr]
        train=z[tr,1]
        seed=INNER[s]
        if g<0:
            inputs=np.stack([z[keep][:,[0,2]],H[m,keep]])
        else:
            inputs=z[~keep&(TRIAL!=trial)][:,[0,2]]
    assert (np.bincount(labels)==len(labels)//K).all()
    assert train.shape==(len(labels),336)
    clf=estimator('leaf1',seed).fit(train,labels)
    out=clf.predict(inputs.reshape(-1,336)).reshape(inputs.shape[:-1])
    return job,out


def fill(dest,value,mask):
    assert (dest[mask]==-1).all() and dest[mask].shape==value.shape
    dest[mask]=value


def inner(d,pool):
    fold=d.person.to_numpy()-1
    trial=d.trial.to_numpy()
    p=np.full((5,2,15,len(INNER),len(d),2),-1,np.int8)
    pairs=[(i,-1) for i in range(15)]+list(combinations(range(15),2))
    tasks=[(i,j,m,s,t) for (i,j),m,s,t in product(pairs,range(2),range(len(INNER)),[1,2])]
    for n,((f,g,m,s,t),result) in enumerate(pool.map(run,tasks,chunksize=4),1):
        if g==-1:
            kept=fold!=f
            for i,which in enumerate([trial==t,trial!=t]):
                for j,vals in enumerate(result):
                    fill(p[2*i+j,m,f,s],vals[which[kept]],kept&which)
        else:
            active=((fold==f)|(fold==g))&(trial!=t)
            for outer,validate in [(f,g),(g,f)]:
                fill(p[4,m,outer,s],result[fold[active]==validate],active&(fold==validate))
        if n%480==0: print('inner fits',n,flush=True)
    for f in range(15):
        v=p[:,:,f]
        assert (v[:,:,:,fold==f]==-1).all()
        assert v[:,:,:,fold!=f].min()>=0 and v.max()<K
    np.savez_compressed(F/'inner.npz',pred=p,seeds=INNER,methods=NAMES,criteria=CRITERIA,
                        record=d.record.to_numpy(),fold=fold,trial=trial)


def outer(d,pool):
    # The only information passed from the choice stage is whether all folds were selected.
    c=pd.read_csv(F/'choices.csv')
    assert set(zip(c.outer,c.criterion))==set(product(range(1,16),CRITERIA)) and len(c)==75
    fold=d.person.to_numpy()-1
    p=np.full((2,len(FINAL),len(d),3),-1,np.int8)
    tasks=[(f,-1,m,s,0) for f,m,s in product(range(15),range(2),range(len(FINAL)))]
    for n,((f,_,m,s,_),result) in enumerate(pool.map(run,tasks,chunksize=2),1):
        fill(p[m,s],result,fold==f)
        if n%150==0: print('outer fits',n,flush=True)
    assert p.min()>=0 and p.max()<K and not set(INNER)&set(FINAL)
    np.savez_compressed(F/'outer.npz',pred=p,seeds=FINAL,methods=NAMES,
                        record=d.record.to_numpy(),fold=fold)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('part',choices=['inner','outer'])
    parser.add_argument('--jobs',type=int,default=6)
    opt=parser.parse_args()
    d,full,h=load()
    with ProcessPoolExecutor(max_workers=opt.jobs,initializer=init,initargs=(d,full,h)) as pool:
        (inner if opt.part=='inner' else outer)(d,pool)
