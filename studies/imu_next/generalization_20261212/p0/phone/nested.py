"""Record-first, participant-nested natural prediction replay. Run without -O."""
import sys
import re
from itertools import repeat
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from phone_common import (HERE, OLD, PRIVATE, CACHE, METHODS, SEEDS, FINAL, FOLDS,
                          process, initialize, macro, fit_seeds, choose)


def plan(d):
    pd.testing.assert_frame_equal(d[pd.read_csv(OLD/'records.csv').columns],
                                  pd.read_csv(OLD/'records.csv'), check_dtype=False)
    with ZipFile(CACHE/'partition.zip') as z:
        official = [(u, int(re.search(r'fold_(\d+)', name)[1])) for name in z.namelist()
                    if '_test_' in name for u in z.read(name).decode().split()]
    assert len(dict(official)) == len(official)
    assert (d.uid.map(dict(official)) == d.fold).all()
    assert d.uid.nunique() == d.person.nunique() == len(d[['uid','person']].drop_duplicates()) == 50
    assert d.record.is_unique and not d.duplicated(['uid','timestamp']).any()
    assert not d[['uid','timestamp','bout','person']].isna().any().any()
    assert d.part.value_counts().to_dict() == {'dev':582,'locked':512}
    roles = d[['record','person','fold','part']].copy()
    audits = []
    for f in FOLDS:
        for g in (*FOLDS,-1):
            if f == g:
                continue
            train = d.part.eq('dev') & ~d.fold.isin([f,g])
            target = (d.part.eq('dev') & d.fold.eq(g) if g>=0 else
                      d.part.eq('locked') & d.fold.eq(f))
            assert not (train & target).any()
            excluded = d.fold.eq(f)
            assert not (train & excluded).any()
            if g >= 0:
                assert not (target & excluded).any()
            a, b = d[train], d[target]
            assert set(a.fold)==set(FOLDS)-{f,g} and set(b.fold)=={g if g>=0 else f}
            shared = {}
            for name, key in [('users',['uid']),('sources',['uid','timestamp']),
                              ('records',['record']),('bouts',['uid','bout'])]:
                shared['shared_'+name] = len(a[key].drop_duplicates().merge(b[key].drop_duplicates(),on=key))
            assert not any(shared.values())
            missing = ~b.class_id.isin(a.class_id)
            audits.append(dict(outer=f, inner=g, train_people=a.person.nunique(),
                               target_people=b.person.nunique(),train_records=len(a),target_records=len(b),
                               train_classes=a.class_id.nunique(),target_classes=b.class_id.nunique(),
                               unsupported_windows=3*missing.sum(),
                               unsupported_labels='|'.join(sorted(b.label[missing].unique())), **shared))
            roles[f'o{f}_i{g}'] = np.select([train,target],['train','score'],default='unused')
    roles.to_csv(HERE/'roles.csv',index=False)
    pd.DataFrame(audits).to_csv(HERE/'audit.csv',index=False)
    print('Record-level plans saved, no shared sources in',len(audits),'splits',flush=True)
    return pd.read_csv(HERE/'roles.csv')


def cut(rows, part, jobs):
    # Recut from public signal files only after the recording plan is fixed.
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize, initargs=(CACHE,)) as pool:
        values = list(pool.map(process,repeat(CACHE),rows.to_dict('records'),chunksize=6))
    assert all(v[0]=='ok' for v in values)
    acc = np.array([v[2][0] for v in values],np.float32)
    audio = np.array([v[2][1] for v in values],np.float32)
    lat = rows.latitude.to_numpy(np.float32)
    with np.load(PRIVATE/(part+'.npz')) as z:
        for key, arr in [('record',rows.record),('acc',acc),('natural',audio),('latitude',lat)]:
            np.testing.assert_array_equal(arr,z[key])
    x = np.empty((3,len(rows),3,119),np.float32)
    x[:,:,:,:66] = acc.transpose(1,0,2,3)
    x[:,:,:,66:118] = audio
    x[:,:,:,118] = lat[:,None]
    assert np.isfinite(x).all()
    print(part,len(rows),'re-extracted, all features match',flush=True)
    return x


def fit_pair(pool, train, y, target, seeds):
    # Workers receive ONLY this split's training inputs, labels and target inputs.
    chunks = np.array_split(seeds,10)
    tasks = [(a.reshape(-1,119),np.repeat(y,3),b.reshape(-1,119),ss)
             for a,b in zip(train,target) for ss in chunks]
    return np.concatenate(list(pool.map(fit_seeds,tasks))).reshape(3,len(seeds),target.shape[1],3)


def inner(dev,roles,x,jobs):
    pred = np.full((5,3,len(SEEDS),len(dev),3),-1,np.int8)
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for f in FOLDS:
            for g in FOLDS:
                if f==g:
                    continue
                split = roles.loc[dev.record, f'o{f}_i{g}'].to_numpy()
                a,b = split=='train', split=='score'
                assert (pred[f][:,:,b] == -1).all()
                pred[f][:,:,b] = fit_pair(pool,x[:,a],dev.class_id.to_numpy()[a],x[:,b],SEEDS)
            keep = dev.fold.ne(f).to_numpy()
            assert (pred[f][:,:,~keep]==-1).all()
            scores = macro(np.repeat(dev.class_id.to_numpy()[keep],3),
                           pred[f][:,:,keep].reshape(3,len(SEEDS),-1)).mean(1)
            winner = choose(scores)
            rows.append(dict(outer=f, **dict(zip(METHODS,scores)), winner=METHODS[winner],
                             margin=np.diff(sorted(scores)[-2:])[0]))
            print('locked inner',rows[-1],flush=True)
    np.savez_compressed(HERE/'inner.npz',pred=pred,record=dev.record.to_numpy(),seeds=SEEDS,methods=METHODS)
    pd.DataFrame(rows).to_csv(HERE/'choices.csv',index=False)


def outer(dev,test,roles,x,t,jobs):
    winners = pd.read_csv(HERE/'choices.csv').set_index('outer').winner
    pred = np.full((3,len(FINAL),len(test),3),-1,np.int8)
    selected = np.full(pred.shape[1:],-1,np.int8)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for f in FOLDS:
            r = roles[f'o{f}_i-1']
            a = r.loc[dev.record].eq('train').to_numpy()
            b = r.loc[test.record].eq('score').to_numpy()
            assert (pred[:,:,b]==-1).all() and np.array_equal(b,test.fold.eq(f))
            p = fit_pair(pool,x[:,a],dev.class_id.to_numpy()[a],t[:,b],FINAL)
            with np.load(OLD/'predictions'/f'outer_{f}.npz') as old:
                np.testing.assert_array_equal(old['seeds'],FINAL)
                np.testing.assert_array_equal(old['idx'],np.flatnonzero(b))
                np.testing.assert_array_equal(p,old['pred'][0])
            pred[:,:,b] = p
            selected[:,b] = p[METHODS.index(winners.loc[f])]
            print('outer',f,p.size,'archived predictions verified',flush=True)
    assert pred.min()>=0 and selected.min()>=0
    np.savez_compressed(HERE/'outer.npz',pred=pred,selected=selected,record=test.record.to_numpy(),
                        seeds=FINAL,methods=METHODS)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    jobs = int(sys.argv[1]) if len(sys.argv)>1 else 6
    d = pd.read_csv(PRIVATE/'manifest.csv')
    roles = plan(d).set_index('record')
    dev,test = [d[d.part==part].reset_index(drop=True) for part in ['dev','locked']]
    x = cut(dev,'dev',jobs)
    inner(dev,roles,x,jobs)
    t = cut(test,'locked',jobs)
    outer(dev,test,roles,x,t,jobs)
