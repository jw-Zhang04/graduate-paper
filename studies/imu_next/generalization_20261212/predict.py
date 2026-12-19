"""Train after inner selection, without reading test labels. Save all prespecified paired predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from intake import HERE, OLD, PREV, ROOT, K
from develop import training, inputs
from models import (CHOICES, FINAL, TUNE, fit_predict, np, pd, scores, threadpool_limits,
                    window_ids, shuffled, matched_rows)

FIXED=CHOICES+('single','spread','shuffle','majority','native','no_lat')
EXTENDED=CHOICES+('shuffle',)


def arrays():
    dev,x,ext,xe=training()
    native=inputs(PREV/'dev.npz',dev,0)
    test=pd.read_csv(HERE/'fresh.csv',usecols=['record','person','fold','forward'])
    tx=inputs(ROOT/'fresh'/'features.npz',test)
    tn=inputs(ROOT/'fresh'/'features.npz',test,0)
    assert not set(test.loc[test.forward==1,'person'])-set(dev.person)
    m=matched_rows(dev)
    with np.load(HERE/'design.npz') as z:
        for key,rows in m.items():
            np.testing.assert_array_equal(z[key],rows)
    return dev,x,ext,xe,native,test,tx,tn,m


def init(data):
    global DEV,X,EXT,XE,NATIVE,TEST,TX,TN,MATCHED,TABLES,LIMIT,RANDOM
    LIMIT=threadpool_limits(limits=1)
    DEV,X,EXT,XE,NATIVE,TEST,TX,TN,MATCHED=data
    TABLES={'dev':DEV,'expanded':EXT}
    RANDOM={name:shuffled(d) for name,d in TABLES.items()}


def worker(spec):
    source,panel,method,j=spec
    d=TABLES[source]
    x=XE if source=='expanded' else X
    t=TX
    if method=='native':
        x,t=NATIVE,TN
    if method=='no_lat':
        x,t=X[:,:,:118],TX[:,:,:118]
    test=np.flatnonzero(TEST.forward.to_numpy()==1 if panel<0 else TEST.fold.to_numpy()==panel)
    training_idx=np.flatnonzero(d.fold.to_numpy()!=panel)
    assert len(test)>0 and len(training_idx)>0
    if panel>=0:
        assert not np.intersect1d(d.person.to_numpy()[training_idx],TEST.person.to_numpy()[test]).size
    else:
        assert source=='dev' and TEST.person.iloc[test].isin(d.person).all()
    if method in MATCHED:
        rows=MATCHED[method][j]
        rows=rows[d.fold.to_numpy()[rows//3]!=panel]
        assert len(rows)==len(training_idx)
    else:
        rows=window_ids(training_idx)
    y=RANDOM[source][j] if method=='shuffle' else d.class_id.to_numpy()
    yy=y[rows//3]
    train=x.reshape(-1,x.shape[-1])[rows]
    target=t[test].reshape(-1,t.shape[-1])
    train_p,p=fit_predict(method,FINAL[j],train,yy,target)
    return spec,test,p.reshape(-1,3),scores(yy,train_p,K)


def jobs_list():
    for src,panels,methods in [('dev',range(-1,5),FIXED),('expanded',range(5),EXTENDED)]:
        for panel,md in product(panels,methods):
            for j in (range(1) if md in ('linear','majority') else range(len(FINAL))):
                yield src,panel,md,j


def run(jobs):
    assert not set(TUNE)&set(FINAL)
    selected=pd.read_csv(HERE/'selected.csv')
    assert len(selected)==11
    data=arrays()
    dev,x,ext,xe,_,test,_,_,_=data
    paths={'unseen':('dev',FIXED),'forward':('dev',FIXED),'expanded':('expanded',EXTENDED)}
    ps={key:np.full((len(methods),len(FINAL),len(test),3),-1,np.int8) for key,(_,methods) in paths.items()}
    stats=[]
    all_jobs=list(jobs_list())
    print(len(all_jobs),'outer fits',flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=init,initargs=(data,)) as pool:
        for count,(spec,ix,p,train) in enumerate(pool.map(worker,all_jobs,chunksize=3),1):
            src,panel,method,j=spec
            key='expanded' if src=='expanded' else 'forward' if panel==-1 else 'unseen'
            i=paths[key][1].index(method)
            js=slice(None) if method in ('linear','majority') else slice(j,j+1)
            target=ps[key][i,js]
            assert (target[:,ix]<0).all()
            target[:,ix]=p
            stats.append([key,panel,method,int(FINAL[j]),*train])
            if count%300==0: print('fits',count,'/',len(all_jobs),flush=True)
    for key,(src,methods) in paths.items():
        m=test.forward.eq(1).to_numpy() if key=='forward' else np.ones(len(test),bool)
        assert (ps[key][:,:,m]>=0).all() and (ps[key][:,:,~m]==-1).all()
        select=np.full((len(FINAL),len(test),3),-1,np.int8)
        opts=selected[selected.training==('time' if key=='forward' else src)]
        for row in opts.itertuples():
            use=m if row.outer==-1 else test.fold.eq(row.outer).to_numpy()
            assert (select[:,use]==-1).all()
            select[:,use]=ps[key][methods.index(row.selected)][:,use]
        assert (select[:,m]>=0).all()
        np.savez_compressed(HERE/f'pred_{key}.npz',record=test.record.to_numpy(),methods=methods+('tuned',),
                         seeds=FINAL,pred=np.concatenate([ps[key],select[None]],axis=0),keep=m)
    t=pd.DataFrame(stats,columns='regime panel model seed train_f1 train_accuracy'.split())
    t.to_csv(HERE/'training.csv',index=False,float_format='%.10g')
    print(t.groupby(['regime','model']).train_f1.mean().round(3))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--jobs',type=int,default=6)
    run(a.parse_args().jobs)
