"""Run both accelerometer representations with identical matched rows for held-out people."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys

from design_phone import Q,P,SEEDS,NAMES,UNITS,CONTEXT,frames,np,pd
sys.path.insert(0,str(P))
from intake import PREV,ROOT
from develop import inputs
from models import estimator,threadpool_limits


def prepare_inputs():
    a,b,d=frames()
    tables=[pd.read_csv(path,usecols=['record','person','fold']) for path in [P/'fresh.csv',P/'followup'/'test.csv']]
    t=pd.concat(tables,ignore_index=True)
    x=[]; tx=[]
    for unit in [1,0]:
        x.append(np.concatenate([inputs(ROOT/'archive'/'features.npz',a,unit),inputs(PREV/'dev.npz',b,unit)]))
        tx.append(np.concatenate([inputs(ROOT/folder/'features.npz',sub,unit)
                                  for folder,sub in zip(('fresh','followup'),tables)]))
    for arr in [x,tx]:
        np.testing.assert_array_equal(arr[0][:,:,66:],arr[1][:,:,66:])
        assert (arr[0][:,:,:66]!=arr[1][:,:,:66]).any()
    with np.load(Q/'plan.npz') as z:
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        assert z['methods'].tolist()==NAMES
        plans={(i,f):z[f'{context}_{f}'] for i,context in enumerate(CONTEXT) for f in range(5)}
    for (i,f),plan in plans.items():
        assert (d.fold.to_numpy()[plan]!=f).all()
        assert not np.isin(d.person.to_numpy()[plan],t.person[t.fold==f]).any()
    return d,np.stack(x),t,np.stack(tx),plans


def init(state,uniform):
    global X,TX,TEST,Y,PLAN,LIMIT,UNIFORM
    UNIFORM=uniform
    LIMIT=threadpool_limits(limits=1)
    d,X,t,TX,PLAN=state
    Y=d.class_id.to_numpy()
    TEST=t.fold.to_numpy()


def train(spec):
    i,f,a,j=spec
    rows=PLAN[i,f][a,j]
    y=np.repeat(Y[rows],3)
    p=[]
    for x,t in zip(X,TX):
        model=estimator('leaf1',SEEDS[j])
        if UNIFORM:
            model.set_params(class_weight=None)
        model.fit(x[rows].reshape(-1,119),y)
        p.append(model.predict(t[TEST==f].reshape(-1,119)).reshape(-1,3))
    return spec,np.stack(p)


def main(jobs,uniform):
    state=prepare_inputs()
    t=state[2]
    work=list(product(range(2),range(5),range(3),range(len(SEEDS))))
    pred=np.full((2,3,2,len(SEEDS),len(t),3),-1,np.int8)
    print('Fitting',len(work)*2,'models',flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=init,initargs=(state,uniform)) as pool:
        for n,((i,f,a,j),p) in enumerate(pool.map(train,work,chunksize=3),1):
            dest=pred[i,a,:,j]
            mask=t.fold.to_numpy()==f
            assert (dest[:,mask]==-1).all()
            dest[:,mask]=p
            if n%150==0: print(n*2,len(work)*2,flush=True)
    assert pred.min()>=0 and pred.max()<15
    filename='uniform_predictions.npz' if uniform else 'predictions.npz'
    np.savez_compressed(Q/filename,pred=pred,seeds=SEEDS,record=t.record.to_numpy(),
                        people=t.person.to_numpy(),fold=t.fold.to_numpy(),methods=NAMES,units=UNITS,context=CONTEXT)


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--jobs',type=int,default=6)
    a.add_argument('--uniform',action='store_true')
    cfg=a.parse_args()
    main(cfg.jobs,cfg.uniform)
