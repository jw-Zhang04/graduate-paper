"""Inner selection on development sources only. This module never opens the new test data."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

from intake import HERE, PREV, OLD, ROOT, K, freeze_table
from models import (np, pd, CHOICES, TUNE, shared_init, evaluate_tuning, matched_rows)
from design import meta


def inputs(path, d, unit=1):
    with np.load(path) as a:
        np.testing.assert_array_equal(a["record"],d.record)
        x=np.empty((len(d),3,119),np.float32)
        x[:,:,:66]=a["acc"][:,unit]
        x[:,:,66:118]=a["natural"]
        x[:,:,118]=a["latitude"][:,None]
        assert np.isfinite(x).all()
        return x


def training():
    dev=meta('dev')
    arch=pd.read_csv(HERE/'archive.csv')
    x=inputs(PREV/'dev.npz',dev)
    h=inputs(ROOT/'archive'/'features.npz',arch)
    ext=pd.concat([dev,arch],ignore_index=True)
    assert ext.groupby('person').fold.nunique().max()==1
    assert ext.groupby('class_id').label.nunique().max()==1
    assert ext.groupby('person').platform.nunique().max()==1
    return dev,x,ext,np.concatenate([x,h])


def time_split(d):
    # Original source order matches the encoded development manifest.
    raw=pd.read_csv(PREV/'manifest.csv').query("part=='dev'").reset_index(drop=True)
    pd.testing.assert_frame_equal(d,raw[d.columns],check_dtype=False)
    mask=np.zeros(len(raw),bool)
    val=np.zeros(len(raw),bool)
    for person,r in raw.groupby('person',sort=True):
        a=r.sort_values('timestamp')
        assert len(a)%3==0
        tr=a.iloc[:2*len(a)//3]
        vs=a[(a.timestamp>=tr.timestamp.max()+3600)&(~a.bout.isin(tr.bout))]
        mask[tr.index]=True
        val[vs.index]=True
    assert not (mask&val).any()
    assert not raw[mask].merge(raw[val],on=['person','bout']).shape[0]
    assert set(raw[val].person).issubset(raw[mask].person)
    return np.flatnonzero(mask),np.flatnonzero(val)


def support(d,train,test,src,panel):
    tr=d.iloc[train]
    vs=d.iloc[test]
    if src!='time':
        assert set(tr.person).isdisjoint(vs.person)
    ty=np.unique(tr.class_id)
    return dict(training=src,omitted=str(panel),training_people=tr.person.nunique(),
                validation_people=vs.person.nunique(),training_records=len(tr),validation_records=len(vs),
                training_classes=len(ty),validation_classes=vs.class_id.nunique(),
                validation_no_training_records=(~vs.class_id.isin(ty)).sum())


def tune(jobs):
    dev,x,ext,xe=training()
    tr,va=time_split(dev)
    f={'dev':x,'expanded':xe,'time':x}
    labels={'dev':dev.class_id.to_numpy(),'expanded':ext.class_id.to_numpy(),'time':dev.class_id.to_numpy()}
    folds={'dev':dev.fold.to_numpy(),'expanded':ext.fold.to_numpy(),'time':None}
    todo=[]; audit=[]
    for src,d in [('dev',dev),('expanded',ext)]:
        for pair in combinations(range(5),2):
            mask=d.fold.isin(pair).to_numpy()
            train,valid=np.flatnonzero(~mask),np.flatnonzero(mask)
            todo.extend((src,pair,train,valid,name) for name in CHOICES)
            audit.append(support(d,train,valid,src,pair))
    todo.extend(('time',(-1,),tr,va,name) for name in CHOICES)
    audit.append(support(dev,tr,va,'time',(-1,)))
    freeze_table(HERE/'inner_support.csv',pd.DataFrame(audit))
    np.savez_compressed(HERE/'design.npz',time_train=tr,time_valid=va,**matched_rows(dev))
    print('Inner selection',len(todo),'tasks,',len(todo)//4*(len(TUNE)*3+1),'fits. Forward validation records:',len(va),flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=shared_init,initargs=(f,labels,K)) as pool:
        summary,decision,panels,results=evaluate_tuning(pool,todo,labels,folds,K)
    summary.to_csv(HERE/'inner_scores.csv',index=False,float_format='%.10g')
    panels.to_csv(HERE/'inner_panels.csv',index=False,float_format='%.10g')
    freeze_table(HERE/'selected.csv',decision)
    np.savez_compressed(HERE/'inner_predictions.npz',seeds=TUNE,**results)
    print(decision.to_string(index=False))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--jobs',type=int,default=6)
    tune(p.parse_args().jobs)
