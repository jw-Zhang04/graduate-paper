"""Common frozen candidates. X has one row of three windows per actual recording."""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CHOICES=('leaf1','leaf5','leaf20','linear')
TUNE=np.arange(7101,7113)
FINAL=np.arange(7201,7231)


def estimator(name, seed):
    if name=='linear':
        return make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',
                             solver='lbfgs',max_iter=3000,random_state=int(seed)))
    assert name in CHOICES
    return ExtraTreesClassifier(n_estimators=128,criterion='entropy',class_weight='balanced',
                                max_features='sqrt',min_samples_leaf=int(name[4:]),
                                random_state=int(seed),bootstrap=False,n_jobs=1)


def fit_predict(name, seed, x, y, test):
    if name=='majority':
        j=np.bincount(y).argmax()
        return np.full(len(y),j,np.int8),np.full(len(test),j,np.int8)
    if name in ('spread','shuffle','native','no_lat','single'):
        name='leaf1'
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model=estimator(name,seed).fit(x,y)
    return model.predict(x).astype(np.int8),model.predict(test).astype(np.int8)


def scores(y,pred,k):
    y=np.asarray(y,dtype=np.int32)
    p=np.asarray(pred,dtype=np.int32)
    assert p.shape[-1]==len(y) and p.min()>=0 and p.max()<k and y.min()>=0 and y.max()<k
    a=p.reshape(-1,len(y))
    idx=np.arange(len(a),dtype=np.int32)[:,None]*k*k+y*k+a
    cm=np.bincount(idx.ravel(),minlength=len(a)*k*k).reshape(-1,k,k)
    tp=np.diagonal(cm,axis1=1,axis2=2)
    f1=(200*tp/np.maximum(cm.sum(1)+cm.sum(2),1)).mean(1)
    acc=100*tp.sum(1)/len(y)
    return np.stack([f1,acc],axis=-1).reshape(p.shape[:-1]+(2,))


def window_ids(idx):
    return (3*np.asarray(idx)[:,None]+np.arange(3)).reshape(-1)


def matched_rows(table):
    # Index whole person/class triples once. For every three fits, expose each
    # time position of every recording exactly once in each training strategy.
    groups=table.groupby(['person','class_id'],sort=True).indices
    triples=np.stack(list(groups.values()))
    assert triples.shape==(len(groups),3)
    assert np.array_equal(np.sort(triples.ravel()),np.arange(len(table)))
    single=[]; spread=[]
    rng=np.random.default_rng(14417)
    for start in range(0,len(FINAL),3):
        perm=np.array([rng.permutation(block) for block in triples])
        order=np.array([rng.permutation(block) for block in triples])
        for shift in range(3):
            single.append(window_ids(perm[:,shift]))
            spread.append((3*np.roll(order,shift,axis=1)+np.arange(3)).ravel())
        for col in [single,spread]:
            assert np.array_equal(np.sort(np.ravel(col[-3:])),np.arange(len(table)*3))
    a,b=map(np.asarray,[single,spread])
    for field in ('person','fold','class_id'):
        arr=table[field].to_numpy()
        np.testing.assert_array_equal(arr[a//3],arr[b//3])
    assert np.array_equal(a%3,b%3)
    return {'single':a,'spread':b}


def shuffled(table):
    y=table.class_id.to_numpy()
    p=table.person.to_numpy()
    rng=np.random.default_rng(14418)
    z=np.tile(y,(len(FINAL),1))
    for idx in table.groupby('person',sort=True).indices.values():
        for row in z:
            row[idx]=rng.permutation(y[idx])
        assert (np.sort(z[:,idx],axis=1)==np.sort(y[idx])).all()
    assert len(p)==z.shape[1]
    return z


def shared_init(features,labels,k):
    global X,Y,K,LIMIT
    LIMIT=threadpool_limits(limits=1)
    X,Y,K=features,labels,k


def tuning_job(item):
    source,block,train,valid,name=item
    x=X[source]
    y=Y[source]
    train_win=window_ids(train)
    val_win=window_ids(valid)
    assert not np.intersect1d(train_win,val_win).size
    tr=x.reshape(-1,x.shape[-1])[train_win]
    ty=y[train_win//3]
    tx=x.reshape(-1,x.shape[-1])[val_win]
    vy=y[val_win//3]
    det=name=='linear'
    run=TUNE[:1] if det else TUNE
    preds=[]; ts=[]
    for seed in run:
        fit,p=fit_predict(name,seed,tr,ty,tx)
        preds.append(p)
        ts.append(scores(ty,fit,K))
    if det:
        preds*=len(TUNE)
        ts*=len(TUNE)
    return source,block,name,val_win,np.stack(preds),np.stack(ts),scores(vy,np.stack(preds),K)


def evaluate_tuning(pool,jobs,labels,folds,k):
    # A pair of omitted folds fits once and predicts both. Only the inner one
    # enters scores for a given outer fold.
    tables=[]; oof={}; results={}; choices=[]; detail=[]
    for source,block,name,rows,p,ts,vs in pool.map(tuning_job,jobs):
        oof[source,block,name]=(rows,p)
        detail.append([source,str(block),name,len(rows)//3,*ts.mean(0),*vs.mean(0)])
    for source in labels:
        y=labels[source]
        held=folds[source]
        for panel in (sorted(np.unique(held)) if held is not None else [-1]):
            lines=[]
            mask=held!=panel if held is not None else np.ones(len(y),bool)
            for name in CHOICES:
                p=np.full((len(TUNE),len(y)*3),-1,np.int8)
                for (src,block,mdl),(rows,pred) in oof.items():
                    if src!=source or name!=mdl or panel not in block: continue
                    use=mask[rows//3]
                    assert (p[:,rows[use]]<0).all()
                    p[:,rows[use]]=pred[:,use]
                take=p[0]>=0
                assert take.any() and (p[:,take]>=0).all() and (p[:,~take]==-1).all()
                if held is not None:
                    assert np.array_equal(take,np.repeat(mask,3))
                out=scores(np.repeat(y,3)[take],p[:,take],k)
                results[f'{source}_{panel}_{name}']=p
                lines.append(out[:,0])
                tables.append([source,panel,name,take.sum()//3,*out.mean(0)])
            per=np.stack(lines)
            winner=int(per.mean(1).argmax())
            choices.append([source,panel,CHOICES[winner],per[winner].mean(),
                            CHOICES[per[:,:6].mean(1).argmax()],CHOICES[per[:,6:].mean(1).argmax()]])
    summary=pd.DataFrame(tables,columns='training outer candidate records macro_f1 accuracy'.split())
    decision=pd.DataFrame(choices,columns='training outer selected macro_f1 first6 last6'.split())
    panels=pd.DataFrame(detail,columns='training omitted candidate records train_f1 train_acc validation_f1 validation_acc'.split())
    return summary,decision,panels,results
