"""Sensitivity to changing the training people. Use original subjects and prediction targets."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import re
import sys

R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))

from intake import CACHE, ROOT, HERE, np, pd, members, platform_map, K, freeze_table
from develop import inputs,training
from models import (TUNE, FINAL, CHOICES, scores, window_ids, threadpool_limits, evaluate_tuning,
                    shared_init, matched_rows, fit_predict)

ROTATIONS=range(9201,9205)
NAMES=CHOICES+('single','spread','extra_leaf1')


def splits():
    with ZipFile(CACHE/'partition.zip') as a:
        fold={uid:int(re.search(r'fold_(\d+)',n)[1]) for n in a.namelist()
              if '_test_' in n for uid in a.read(n).decode().split()}
    platform=platform_map(CACHE)
    with ZipFile(CACHE/'features.zip') as a:
        names=sorted(members(a))
    table=pd.DataFrame([(i,platform[key],fold[key]) for i,key in enumerate(names,1)],
                       columns=['person','platform','official'])
    for m in ROTATIONS:
        rng=np.random.default_rng(m)
        new=table.official.to_numpy(copy=True)
        for ix in table.groupby('platform',sort=True).indices.values():
            new[ix]=rng.permutation(new[ix])
        assert not np.array_equal(table.official.to_numpy(),new)
        table[str(m)]=new
    freeze_table(R/'people.csv',table)
    return table.set_index('person')


def matrices():
    dev,x,expanded,xe=training()
    lookup=splits()
    for d in (dev,expanded):
        np.testing.assert_array_equal(d.fold,d.person.map(lookup.official))
    return dev,x,expanded,xe,lookup


def tune(workers):
    dev,x,_,_,lookup=matrices()
    y=dev.class_id.to_numpy()
    tasks=[]
    targets={}; panels={}; feat={}
    checks=[]
    for m in ROTATIONS:
        name='rotation'+str(m)
        fold=dev.person.map(lookup[str(m)]).to_numpy()
        targets[name]=y
        panels[name]=fold
        feat[name]=x
        for pair in combinations(range(5),2):
            inside=np.isin(fold,pair)
            train=np.flatnonzero(~inside)
            valid=np.flatnonzero(inside)
            assert not set(dev.person.iloc[train])&set(dev.person.iloc[valid])
            assert len(train)*len(valid)>0
            tasks.extend((name,pair,train,valid,c) for c in CHOICES)
            checks.append((m,*pair,len(train),len(valid),len(np.unique(y[train])),
                           (~np.isin(y[valid],y[train])).sum()))
    pd.DataFrame(checks,columns='seed omit1 omit2 train_records held_records train_classes unsupported'.split()).to_csv(
        R/'inner_support.csv',index=False)
    print('Inner',len(tasks)//4*(3*len(TUNE)+1),'fits',flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=shared_init,initargs=(feat,targets,K)) as pool:
        table,choices,details,preds=evaluate_tuning(pool,tasks,targets,panels,K)
    np.savez_compressed(R/'inner.npz',seeds=TUNE,**preds)
    table.to_csv(R/'inner.csv',index=False,float_format='%.10g')
    details.to_csv(R/'inner_panels.csv',index=False,float_format='%.10g')
    guard=[]
    for row in choices.itertuples():
        cases=table[(table.training==row.training)&(table.outer==row.outer)]
        base=cases[cases.candidate=='leaf1'].iloc[0]
        eligible=cases[cases.accuracy>=base.accuracy]
        best=eligible.loc[eligible.macro_f1.idxmax()]
        guard.append(best.candidate if best.macro_f1>base.macro_f1 else 'leaf1')
    choices['guard']=guard
    freeze_table(R/'chosen.csv',choices)
    print(choices.groupby(['training','selected','guard']).size().to_string(),flush=True)


def init(data):
    global DATA,TX,TE,ROWS,SPLITS,LIMIT
    LIMIT=threadpool_limits(limits=1)
    d,x,e,xe,SPLITS,TE,TX=data
    DATA=[(x,d.class_id.to_numpy(),d.person.to_numpy()),(xe,e.class_id.to_numpy(),e.person.to_numpy())]
    ROWS=matched_rows(d)


def job(spec):
    m,f,name,j=spec
    x,y,who=DATA[int(name=='extra_leaf1')]
    mask=SPLITS[m]
    train=mask[who]!=f
    test=mask[TE]==f
    assert not np.intersect1d(who[train],TE[test]).size
    if name in ROWS:
        r=ROWS[name][j]
        rows=r[train[r//3]]
    else:
        rows=window_ids(np.flatnonzero(train))
    assert len(rows)==train.sum()*(1 if name in ROWS else 3)
    _,p=fit_predict(name if name!='extra_leaf1' else 'leaf1',FINAL[j],x.reshape(-1,119)[rows],
                    y[rows//3],TX[test].reshape(-1,119))
    return spec,p.reshape(-1,3)


def outer(workers):
    dev,x,e,xe,lookup=matrices()
    d1=pd.read_csv(HERE/'fresh.csv',usecols=['record','person','fold'])
    d2=pd.read_csv(HERE/'followup'/'test.csv',usecols=['record','person','fold'])
    both=pd.concat([d1,d2],ignore_index=True)
    np.testing.assert_array_equal(both.fold,both.person.map(lookup.official))
    tx=np.concatenate([inputs(ROOT/'fresh'/'features.npz',d1),inputs(ROOT/'followup'/'features.npz',d2)])
    splits_={m:np.r_[-1,lookup[str(m)].to_numpy()] for m in ROTATIONS}
    users=both.person.to_numpy()
    jobs=[];support=[]
    for m,v in splits_.items():
        for f in range(5):
            train=dev[v[dev.person]!=f]
            aug=e[v[e.person]!=f]
            support.append([m,f,train.person.nunique(),len(train),train.class_id.nunique(),
                            len(aug),aug.class_id.nunique(),(v[d1.person]==f).sum(),(v[d2.person]==f).sum()])
            assert (v[users]==f).any()
            for name in NAMES:
                jobs.extend((m,f,name,j) for j in range(1 if name=='linear' else len(FINAL)))
    pd.DataFrame(support,columns='seed outer train_people train_records train_classes expanded expanded_classes first second'.split()).to_csv(
        R/'support.csv',index=False)
    print('Outer',len(jobs),'fits',flush=True)
    data=(dev,x,e,xe,splits_,users,tx)
    pred=np.full((len(ROTATIONS),len(NAMES),len(FINAL),len(both),3),-1,np.int8)
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(data,)) as pool:
        for i,(spec,p) in enumerate(pool.map(job,jobs,chunksize=4),1):
            m,f,name,j=spec
            array=pred[ROTATIONS.index(m),NAMES.index(name)]
            v=array if name=='linear' else array[j:j+1]
            mask=splits_[m][users]==f
            assert (v[:,mask]==-1).all()
            v[:,mask]=p
            if i%400==0: print(i,len(jobs),flush=True)
    assert pred.min()>=0
    np.savez_compressed(R/'predictions.npz',pred=pred,first=d1.record.to_numpy(),second=d2.record.to_numpy(),
                        models=NAMES,panels=list(ROTATIONS),seeds=FINAL)


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--jobs',type=int,default=7)
    a.add_argument('--stage',choices=['both','inner','outer'],default='both')
    opts=a.parse_args()
    if opts.stage!='outer': tune(opts.jobs)
    if opts.stage!='inner': outer(opts.jobs)
