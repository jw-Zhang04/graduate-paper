"""Run frozen wave-one procedures again on second-wave targets. Reproduce wave one at the same time."""
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser

from sample import F, DEST, np, pd
from intake import HERE, K, ROOT
from develop import inputs,training
from models import threadpool_limits, FINAL, matched_rows, shuffled, window_ids, fit_predict

NAMES=('leaf1','tuned','single','spread','extra_leaf1','shuffle')


def init():
    global TABLES,D,T,ROWS,Y0,CHOICE,LIMIT
    LIMIT=threadpool_limits(limits=1)
    base,x,extended,xe=training()
    TABLES=((base,x),(extended,xe))
    data=[]; matrices=[]
    for table,folder in [(HERE/'fresh.csv',ROOT/'fresh'),(F/'test.csv',DEST)]:
        d=pd.read_csv(table,usecols=['record','person','fold'])
        data.append(d)
        matrices.append(inputs(folder/'features.npz',d))
    D=pd.concat(data,ignore_index=True)
    assert D.groupby('person').fold.nunique().max()==1
    T=np.concatenate(matrices)
    ROWS=matched_rows(base)
    Y0=shuffled(base)
    CHOICE=pd.read_csv(HERE/'selected.csv').query("training=='dev'").set_index('outer').selected.to_dict()


def run_job(spec):
    f,name,j=spec
    d,x=TABLES[int(name=='extra_leaf1')]
    mask=D.fold.to_numpy()==f
    tr=d.fold.to_numpy()!=f
    assert set(d.person[tr]).isdisjoint(D.person[mask])
    if name in ROWS:
        r=ROWS[name][j]
        rows=r[tr[r//3]]
    else:
        rows=window_ids(np.flatnonzero(tr))
    y=Y0[j] if name=='shuffle' else d.class_id.to_numpy()
    model=CHOICE[f] if name=='tuned' else 'leaf1'
    _,p=fit_predict(model,FINAL[j],x.reshape(-1,119)[rows],y[rows//3],T[mask].reshape(-1,119))
    return spec,p.reshape(-1,3)


def predict(jobs):
    init()
    tasks=[(f,name,j) for f in sorted(D.fold.unique()) for name in NAMES for j in range(len(FINAL))]
    result=np.full((len(NAMES),len(FINAL),len(D),3),-1,np.int8)
    with ProcessPoolExecutor(max_workers=jobs,initializer=init) as pool:
        for i,(spec,p) in enumerate(pool.map(run_job,tasks,chunksize=3),1):
            f,name,j=spec
            result[NAMES.index(name),j,D.fold.to_numpy()==f]=p
            if i%180==0: print(i,len(tasks),flush=True)
    assert result.min()>=0
    n=len(pd.read_csv(HERE/'fresh.csv',usecols=['record']))
    for name,p in zip(NAMES,result):
        prefix='expanded' if name=='extra_leaf1' else 'unseen'
        with np.load(HERE/f'pred_{prefix}.npz') as z:
            np.testing.assert_array_equal(z['record'],D.record.iloc[:n])
            np.testing.assert_array_equal(z['seeds'],FINAL)
            np.testing.assert_array_equal(p[:,:n],z['pred'][z['methods'].tolist().index(name.removeprefix('extra_'))])
    print('First-wave predictions reproduced',n*3*len(NAMES)*len(FINAL))
    np.savez_compressed(F/'repeat.npz',pred=result[:,:,n:],record=D.record.to_numpy()[n:],
                        seeds=FINAL,methods=NAMES)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--jobs',type=int,default=5)
    predict(p.parse_args().jobs)
