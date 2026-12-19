"""Independent acquisition. Fresh fits for every external fold, never tune on trials 4/5."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

from prepare_usc import U, K, read, ORDER, np, pd
from models import (FINAL, TUNE, CHOICES, threadpool_limits, matched_rows, shuffled, fit_predict,
                    scores, evaluate_tuning, shared_init, window_ids)

FOLDS=tuple(range(7))
MAIN=CHOICES+('single','spread','shuffle','center200','raw400','center400')
SENS=('leaf1','single','spread','shuffle','center200','raw400','center400')


def tune(workers):
    tr,x,*_=read()
    f=tr.fold.to_numpy()
    y=tr.class_id.to_numpy()
    todo=[]
    for pair in combinations(FOLDS,2):
        skip=np.isin(f,pair)
        train=np.flatnonzero(~skip)
        valid=np.flatnonzero(skip)
        assert not set(tr.person.iloc[train])&set(tr.person.iloc[valid])
        assert len(np.unique(y[train]))==K
        todo.extend(('usc',pair,train,valid,name) for name in CHOICES)
    labels={'usc':y}
    print(len(todo)//4*(len(TUNE)*3+1),'inner fits',flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=shared_init,initargs=({'usc':x[0]},labels,K)) as pool:
        summary,decision,panels,preds=evaluate_tuning(pool,todo,labels,{'usc':f},K)
    for name,frame in [('inner_scores',summary),('selected',decision),('inner_panels',panels)]:
        frame.to_csv(U/f'{name}.csv',index=False,float_format='%.10g')
    np.savez_compressed(U/'inner_predictions.npz',seeds=TUNE,**preds)
    print(decision.to_string(index=False),flush=True)


def init(whole):
    global TR,X,TE,TX,ROWS,RANDOM,LIMIT
    LIMIT=threadpool_limits(limits=1)
    TR,X,TE,TX,_=read(whole)
    ROWS=matched_rows(TR)
    RANDOM=shuffled(TR)


def outer_job(spec):
    f,method,j=spec
    col=ORDER.index(method) if method in ORDER else 0
    test=np.flatnonzero((TE.fold.to_numpy()==f)|(f==-1))
    tr=TR.fold.to_numpy()!=f
    if f>=0: assert set(TR[tr].person).isdisjoint(TE.iloc[test].person)
    if method in ROWS:
        rows=ROWS[method][j]
        rows=rows[tr[rows//3]]
        assert len(rows)==tr.sum()
    else:
        rows=window_ids(np.flatnonzero(tr))
    labels=RANDOM[j] if method=='shuffle' else TR.class_id.to_numpy()
    y=labels[rows//3]
    train=X[col].reshape(-1,64)[rows]
    tx=TX[col,test].reshape(-1,64)
    fit,p=fit_predict('leaf1' if col else method,FINAL[j],train,y,tx)
    return spec,test,p.reshape(-1,3),scores(y,fit,K)


def outer(workers,whole=False):
    tr,_,te,_,_=read(whole)
    names=SENS if whole else MAIN
    specs=[(f,name,j) for f in (-1,)+FOLDS for name in names
           for j in (range(1) if name=='linear' else range(len(FINAL)))]
    print('Outer fits',len(specs),'whole',whole,flush=True)
    preds=np.full((2,len(names),len(FINAL),len(te),3),-1,np.int8)
    stats=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(whole,)) as pool:
        for i,(spec,ix,p,ts) in enumerate(pool.map(outer_job,specs,chunksize=4),1):
            f,method,j=spec
            target=preds[int(f>=0),names.index(method)]
            target=target if method=='linear' else target[j:j+1]
            assert (target[:,ix]==-1).all()
            target[:,ix]=p
            stats.append([f,method,int(FINAL[j]),*ts])
            if i%500==0: print(i,'of',len(specs),flush=True)
    assert preds.min()>=0 and preds.max()<K
    stem='whole' if whole else 'main'
    pd.DataFrame(stats,columns=['fold','method','seed','train_f1','train_accuracy']).to_csv(
        U/f'{stem}_training.csv',index=False,float_format='%.10g')
    np.savez_compressed(U/f'{stem}_predictions.npz',record=te.record.to_numpy(),methods=names,
                        seeds=FINAL,pred=preds,**matched_rows(tr))


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('action',choices=['tune','outer','whole','all'])
    a.add_argument('--jobs',type=int,default=5)
    opts=a.parse_args()
    if opts.action in ('tune','all'): tune(opts.jobs)
    if opts.action in ('outer','all'): outer(opts.jobs)
    if opts.action in ('whole','all'): outer(opts.jobs,True)
