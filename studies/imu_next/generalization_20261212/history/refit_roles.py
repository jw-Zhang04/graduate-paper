"""Apply both previously fixed allocations to every reserved trial, including known people."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import warnings
from sklearn.exceptions import ConvergenceWarning

Q=Path(__file__).resolve().parent
P=Q.parent
B=P/'balance'
sys.path.insert(0,str(B))
from train_balance import sources,np,SEEDS,estimator,threadpool_limits,K

METHOD=['leaf1','linear']
ARMS=['mixed_pairs','all_six']


def init(x,y,test,plans):
    global X,Y,T,PLAN,LIMIT
    LIMIT=threadpool_limits(1)
    X=x.reshape(-1,64)
    Y=np.repeat(y,3)
    T=test.reshape(-1,64)
    PLAN=plans


def predict(task):
    f,j=task
    out=np.empty((2,2,len(T)//3,3),np.int8)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        for a,ix in enumerate(PLAN[f,:,j]):
            for m,name in enumerate(METHOD):
                model=estimator(name,SEEDS[j]).fit(X[ix],Y[ix])
                out[m,a]=model.predict(T).reshape(-1,3)
    return task,out


def run(name,jobs):
    d,x,t,tx=sources(name)
    assert not set(d.record)&set(t.record) and d.trial.max()<=3 and t.trial.min()>=4
    origin='usc' if name=='usc' else 'utd'
    with np.load(B/(origin+'_rows.npz')) as z:
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['methods'][2:],ARMS)
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        plan=z['rows'][:,2:]
    with np.load(B/(name+'_pred.npz')) as z:
        np.testing.assert_array_equal(z['record'][len(d):],t.record)
        old=z['pred'][2:,:,len(d):]
    out=np.full((2,2,len(plan),42,len(t),3),-1,np.int8)
    args=(x,d.class_id.to_numpy(),tx,plan)
    specs=list(product(range(len(plan)),range(42)))
    with ProcessPoolExecutor(max_workers=jobs,initializer=init,initargs=args) as pool:
        for i,((f,j),p) in enumerate(pool.map(predict,specs,chunksize=2),1):
            mask=t.fold.to_numpy()==f
            np.testing.assert_array_equal(p[0][:,mask],old[:,j][:,mask])
            out[:,:,f,j]=p
            if i%84==0: print(name,4*i,'fits',flush=True)
    assert out.min()>=0 and out.max()<K[name]
    np.savez_compressed(Q/(origin+'_pred.npz'),pred=out,method=METHOD,allocations=ARMS,
                        seeds=SEEDS,record=t.record.to_numpy(),person=t.person.to_numpy())
    print(name,len(specs)*4,'fits',old.size,'holdout predictions reproduced',flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--jobs',type=int,default=6)
    opt=parser.parse_args()
    for name in ['usc','center']: run(name,opt.jobs)
