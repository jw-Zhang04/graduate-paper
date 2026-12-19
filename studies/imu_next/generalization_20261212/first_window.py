"""Post-QC sensitivity check: identical fitted decisions on the available first window."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from intake import HERE, ROOT, PREV, CACHE, K, freeze_table, prepare, MAG, MFCC
from models import np, pd, FINAL, matched_rows, shuffled, window_ids, fit_predict, threadpool_limits
from develop import training, inputs
from paired import analyze

NAMES=('leaf1','tuned','single','spread','extra_leaf1','shuffle')


def first(row):
    path=ROOT/'fresh'/'raw'/f"{row['person']:02}_{int(row['timestamp'])}"
    a=np.loadtxt(str(path)+'_acc.dat')
    g=pd.read_csv(str(path)+'_audio.dat',header=None).dropna(axis=1,how='all').to_numpy()
    times=a[:,0]-a[0,0]
    factor=prepare.G if row['platform']=='android' else 1.
    assert np.isclose(np.linalg.norm(a[:,1:],axis=1).mean()/factor,row[MAG],rtol=1e-4,atol=1e-4)
    assert np.isclose(g[:,0].mean(),row[MFCC],rtol=1e-4,atol=1e-4)
    if not np.isfinite(a).all() or not np.isfinite(g).all(): return 'nonfinite',None,times[-1]
    if (np.diff(times)<=0).any(): return 'clock',None,times[-1]
    if times[-1]<4 or len(g)<84: return 'short',None,times[-1]
    mask=times<4
    if mask.sum()<2 or np.diff(np.r_[0,times[mask],4]).max()>.15: return 'gap',None,times[-1]
    signal=prepare.window_values(a,0)
    temp=pd.DataFrame(signal,columns=['X','Y','Z'])
    feat=prepare.feature(temp/factor,0,80).iloc[0].to_numpy()
    x=np.r_[feat,prepare.summarize(g[:84]),row['latitude']].astype(np.float32)
    if not np.isfinite(x).all(): return 'nonfinite_features',None,times[-1]
    return 'ok',x,times[-1]


def extract(jobs):
    source=pd.read_csv(ROOT/'fresh'/'qc.csv')
    with ProcessPoolExecutor(max_workers=jobs,initializer=prepare.initialize,initargs=(CACHE,)) as pool:
        out=list(pool.map(first,source.to_dict('records'),chunksize=8))
    source['first_qc']=[v[0] for v in out]
    source['duration']=[v[2] for v in out]
    assert source.loc[source.qc=='ok','first_qc'].eq('ok').all()
    z=source.groupby(['platform','qc','first_qc']).agg(records=('record','size'),people=('person','nunique'),
           min_duration=('duration','min'),median_duration=('duration','median'),max_duration=('duration','max')).reset_index()
    z.to_csv(HERE/'first_qc.csv',index=False,float_format='%.9g')
    print(z.to_string(index=False),flush=True)
    d=source[source.first_qc=='ok'][['record','person','fold','platform','label','class_id','qc','forward']].reset_index(drop=True)
    x=np.stack([out[i][1] for i in d.record])
    original=pd.read_csv(HERE/'fresh.csv')
    np.testing.assert_array_equal(d.loc[d.qc=='ok','record'],original.record)
    np.testing.assert_array_equal(x[d.qc=='ok'],inputs(ROOT/'fresh'/'features.npz',original)[:,0])
    freeze_table(HERE/'first_cases.csv',d)
    np.savez_compressed(ROOT/'fresh'/'first.npz',x=x,record=d.record.to_numpy())


def init():
    global DATA,TARGET,TEST,PLAN,RANDOM,CHOSEN,LIMIT
    LIMIT=threadpool_limits(limits=1)
    d,x,e,ex=training()
    DATA=((d,x),(e,ex))
    TEST=pd.read_csv(HERE/'first_cases.csv',usecols=['record','person','fold'])
    with np.load(ROOT/'fresh'/'first.npz') as v:
        np.testing.assert_array_equal(TEST.record,v['record'])
        TARGET=v['x']
    PLAN=matched_rows(d)
    RANDOM=shuffled(d)
    CHOSEN=pd.read_csv(HERE/'selected.csv').query("training=='dev'").set_index('outer').selected.to_dict()


def job(spec):
    f,name,j=spec
    d,x=DATA[int(name=='extra_leaf1')]
    valid=TEST.fold.eq(f).to_numpy()
    assert set(d.person[d.fold!=f]).isdisjoint(TEST.person[valid])
    if name in PLAN:
        rows=PLAN[name][j]
        rows=rows[d.fold.to_numpy()[rows//3]!=f]
    else:
        rows=window_ids(np.flatnonzero(d.fold.to_numpy()!=f))
    y=RANDOM[j] if name=='shuffle' else d.class_id.to_numpy()
    candidate=CHOSEN[f] if name=='tuned' else 'leaf1'
    _,p=fit_predict(candidate,FINAL[j],x.reshape(-1,119)[rows],y[rows//3],TARGET[valid])
    return spec,p


def fit(jobs):
    d=pd.read_csv(HERE/'first_cases.csv')
    pred=np.full((len(NAMES),len(FINAL),len(d)),-1,np.int8)
    tasks=[(f,name,j) for f in range(5) for name in NAMES for j in range(len(FINAL))]
    with ProcessPoolExecutor(max_workers=jobs,initializer=init) as pool:
        for (f,name,j),p in pool.map(job,tasks,chunksize=3):
            pred[NAMES.index(name),j,d.fold==f]=p
    assert pred.min()>=0
    # Compare to archived predictions. New inputs cannot change the fitted model.
    for name,p in zip(NAMES,pred):
        src='expanded' if name=='extra_leaf1' else 'unseen'
        with np.load(HERE/f'pred_{src}.npz') as z:
            m=z['methods'].tolist().index(name.removeprefix('extra_'))
            np.testing.assert_array_equal(p[:,d.qc=='ok'],z['pred'][m,:,:,0])
    np.savez_compressed(HERE/'first_predictions.npz',pred=pred,methods=NAMES,seeds=FINAL,record=d.record.to_numpy())
    print('Identical first-window predictions',len(FINAL)*len(NAMES)*d.qc.eq('ok').sum(),flush=True)


def score():
    d=pd.read_csv(HERE/'first_cases.csv')
    with np.load(HERE/'first_predictions.npz') as z:
        np.testing.assert_array_equal(d.record,z['record'])
        predictions=dict(zip(z['methods'].tolist(),z['pred']))
    for key,mask in [('all',np.ones(len(d),bool)),('original',d.qc.eq('ok').to_numpy()),
                     ('additional',d.qc.ne('ok').to_numpy())]:
        pairs={'capacity':('tuned','leaf1'),'diversity':('spread','single'),
               'more_data':('extra_leaf1','leaf1'),'labels':('leaf1','shuffle')}
        subset=d[mask]
        methods={k:v[:,mask,None] for k,v in predictions.items()}
        scores,contrasts=analyze(HERE,'first_'+key,subset,K,methods,pairs,include_rows=key=='all')
        print(key,subset.person.nunique(),len(subset),subset.label.nunique())
        print(scores[['model','macro_f1','accuracy']].round(3).to_string(index=False))
    counts=d.groupby(['class_id','label','fold','qc']).size().rename('records').reset_index()
    counts.to_csv(HERE/'first_support.csv',index=False)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['extract','fit','score','all'])
    a.add_argument('--jobs',type=int,default=5)
    opts=a.parse_args()
    if opts.action in ('extract','all'): extract(opts.jobs)
    if opts.action in ('fit','all'): fit(opts.jobs)
    if opts.action in ('score','all'): score()
