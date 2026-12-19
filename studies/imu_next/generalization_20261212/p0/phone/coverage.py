"""Fixed g, training expansion only. No tuning or changes to P0 selection."""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from zipfile import ZipFile
from phone_common import CACHE, PRIVATE, HERE, FINAL, FOLDS, fit_seeds, process, initialize, np, pd
from bootstrap import draws, score_weighted
from design import DRAWS, meta
from sklearn.metrics import f1_score

HISTORY = CACHE / HERE.parents[1].name / 'archive'


class Archive:
    def __truediv__(self, key):
        assert key=='raw'
        return CACHE/'attoumi_raw'


def assign():
    hist = pd.read_csv(HISTORY/'qc.csv').query('qc=="ok"').reset_index(drop=True)
    orig = pd.read_csv(PRIVATE/'manifest.csv')
    d = pd.concat([orig,hist.assign(part='history')],ignore_index=True)
    assert len(hist)==932 and not d.duplicated(['uid','timestamp']).any()
    assert len(d[['uid','person']].drop_duplicates())==d.uid.nunique()==d.person.nunique()
    assert len(d[['label','class_id']].drop_duplicates())==d.class_id.nunique()==15
    with ZipFile(CACHE/'partition.zip') as z:
        official = {u:int(re.search(r'fold_(\d+)',name)[1]) for name in z.namelist()
                    if '_test_' in name for u in z.read(name).decode().split()}
    assert d.uid.map(official).eq(d.fold).all()
    roles = d[['part','record','person','fold']].copy()
    rows = []
    for f in FOLDS:
        train = d.part.ne('locked') & d.fold.ne(f)
        test = d.part.eq('locked') & d.fold.eq(f)
        roles['o'+str(f)] = np.select([train,test],['train','test'],default='unused')
        assert set(d.uid[train]).isdisjoint(d.uid[test])
        for arm, mask in [('original',train & d.part.eq('dev')),('expanded',train)]:
            a,b = d[mask],d[test]
            for k,c in b.groupby('class_id'):
                s = a[a.class_id==k]
                rows.append(dict(fold=f,arm=arm,class_id=k,train_people=a.person.nunique(),
                                 train_n=len(a),class_people=s.person.nunique(),class_n=len(s),target_n=len(c)))
    roles.to_csv(HERE/'coverage_roles.csv',index=False)
    pd.DataFrame(rows).to_csv(HERE/'coverage_support.csv',index=False)
    return hist,d,pd.read_csv(HERE/'coverage_roles.csv')


def inputs(path,rows):
    with np.load(path) as z:
        np.testing.assert_array_equal(z['record'],rows.record)
        lat = np.repeat(z['latitude'][:,None,None],3,axis=1)
        return np.concatenate([z['acc'][:,1],z['natural'],lat],axis=-1)


def train(jobs):
    hist,d,roles = assign()
    print('Coverage roles saved',flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=initialize,initargs=(CACHE,)) as pool:
        raw = list(pool.map(process,repeat(CACHE),hist.to_dict('records'),repeat(Archive()),chunksize=6))
    assert all(v[0]=='ok' for v in raw)
    xa = inputs(HISTORY/'features.npz',hist)
    np.testing.assert_array_equal(xa[:,:,:66],np.asarray([v[2][0][1] for v in raw],np.float32))
    np.testing.assert_array_equal(xa[:,:,66:118],np.asarray([v[2][1] for v in raw],np.float32))
    print('932 historical natural inputs verified',flush=True)
    dev,test = meta('dev'),meta('locked')
    src = d.part.ne('locked')
    x = np.concatenate([inputs(PRIVATE/'dev.npz',dev),xa])
    target = inputs(PRIVATE/'locked.npz',test)
    np.testing.assert_array_equal(d.loc[~src,'record'],test.record)
    np.testing.assert_array_equal(d.loc[src,'record'],np.r_[dev.record,hist.record])
    p = np.full((len(FINAL),len(test),3),-1,np.int8)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for f in FOLDS:
            a = roles.loc[src,'o'+str(f)].eq('train').to_numpy()
            b = roles.loc[~src,'o'+str(f)].eq('test').to_numpy()
            yy = np.repeat(d.class_id[src].to_numpy()[a],3)
            assert np.array_equal(b,test.fold==f)
            tasks = [(x[a].reshape(-1,119),yy,target[b].reshape(-1,119),ss)
                     for ss in np.array_split(FINAL,10)]
            p[:,b] = np.concatenate(list(pool.map(fit_seeds,tasks))).reshape(len(FINAL),-1,3)
            print('fold',f,'trained',a.sum(),'records',len(np.unique(yy)),'classes',flush=True)
    assert p.min()>=0
    np.savez_compressed(HERE/'coverage.npz',pred=p,seeds=FINAL,record=test.record.to_numpy())


def score():
    dev,test = meta('dev'),meta('locked')
    people,w = draws(dev)
    w = w[:DRAWS+1]
    with np.load(HERE/'outer.npz') as z, np.load(HERE/'coverage.npz') as u:
        for f in (z,u):
            np.testing.assert_array_equal(f['record'],test.record)
            np.testing.assert_array_equal(f['seeds'],FINAL)
        p = np.stack([z['pred'][z['methods'].tolist().index('common_g')],u['pred']])
    y = np.repeat(test.class_id.to_numpy(),3)
    pi = np.repeat(np.searchsorted(people,test.person),3)
    q = p.reshape(2,len(FINAL),-1)
    f = score_weighted(y,pi,w,q)[0]
    for j in range(2):
        np.testing.assert_allclose(f[0,j],[100*f1_score(y,v,average='macro',labels=range(15),
                                                      zero_division=0) for v in q[j]])
    hit = q==y
    acc = 100*(w[:,pi]@hit.mean(axis=1).T)/w[:,pi].sum(axis=1)[:,None]
    people_hits = np.stack([hit[:,:,pi==j].mean((1,2)) for j in range(len(people))])
    df = pd.DataFrame(100*people_hits,columns=['original','expanded'])
    df.insert(0,'person',people)
    df.to_csv(HERE/'coverage_people.csv',index=False)
    rows = []
    for metric,values in [('macro_f1',f.mean(2)),('accuracy',acc)]:
        diff = values[:,1]-values[:,0]
        lo,hi = np.quantile(diff[1:],[.025,.975])
        rows.append([metric,*values[0],diff[0],lo,hi])
    result = pd.DataFrame(rows,columns='metric original expanded gain p025 p975'.split())
    result.to_csv(HERE/'coverage_scores.csv',index=False)
    print(result.round(4).to_string(index=False))
    labels = test.groupby('class_id').agg(label=('label','first'),people=('person','nunique'),
                                           records=('record','size'))
    for name,forecasts in zip(['original','expanded'],q):
        labels[name] = 100*np.mean([f1_score(y,r,average=None,labels=range(15),zero_division=0)
                                    for r in forecasts],axis=0)
    labels['macro_contribution'] = (labels.expanded-labels.original)/15
    np.testing.assert_allclose(labels.macro_contribution.sum(),result.gain.iloc[0])
    labels.to_csv(HERE/'coverage_classes.csv')
    support = pd.read_csv(HERE/'coverage_support.csv')
    for name in ['original','expanded']:
        miss = support[(support.arm==name)&(support.class_people==0)]
        pairs = set(zip(miss.fold,miss.class_id))
        m = np.repeat([(a,b) in pairs for a,b in zip(test.fold,test.class_id)],3)
        assert m.sum()==(24 if name=='original' else 0)
        print(name,'unsupported',m.sum(),'correct totals across seeds',hit[:,:,m].sum((1,2)))
    print('person equal accuracy',df[['original','expanded']].mean().to_list())


if __name__=='__main__':
    if len(sys.argv)>1:
        train(int(sys.argv[1]))
    else:
        score()
