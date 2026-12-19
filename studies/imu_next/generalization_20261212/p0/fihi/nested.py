"""FiHi v2: split complete people before windowing either sensor."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
F = BASE / 'fihi'
sys.path[:0] = [str(F), str(BASE)]
from prepare_fihi import aligned, features, spectral, CACHE, KEY
from models import estimator, scores, threadpool_limits

SEEDS = np.arange(9801, 9813)
METHODS = ['raw', 'center']
PEOPLE = range(1, 16)


def freeze(name, data):
    p = HERE / name
    if p.exists():
        pd.testing.assert_frame_equal(pd.read_csv(p), data, check_dtype=False, atol=1e-10, rtol=1e-10)
    else:
        data.to_csv(p, index=False, float_format='%.14g')


def plan():
    d = pd.read_csv(F/'records.csv')
    np.testing.assert_array_equal(d[KEY], list(product(PEOPLE, range(20), [1, 2])))
    np.testing.assert_array_equal(d.record, np.arange(600))
    assert d.eligible.eq(1).all()
    assert d.n_rows_imu.eq(d.n_rows_high).all() and d.start_imu.eq(d.start_high).all()
    for name in ['imu','high']:
        blocks = pd.read_csv(F/(name+'_blocks.csv'))
        np.testing.assert_array_equal(blocks.block, np.arange(600))
        np.testing.assert_array_equal(blocks.offset, blocks.n_rows.cumsum()-blocks.n_rows)
        assert blocks.offset.iloc[-1]+blocks.n_rows.iloc[-1] == 4282200
        assert (blocks.start.ge(0) & (blocks.start+900 <= blocks.n_rows)).all()
        indices = d['block_'+name]
        np.testing.assert_array_equal(np.sort(indices), np.arange(600))
        for col in [*KEY, 'offset', 'start', 'n_rows']:
            np.testing.assert_array_equal(blocks[col].to_numpy()[indices], d[col if col in KEY else col+'_'+name])
    # One row per recording. 0=train, 1=validation, 2=outer test.
    manifest = d[KEY+['record','block_imu','block_high']].copy()
    p = d.person.to_numpy()
    roles, checks = {}, []
    for a in PEOPLE:
        for b in range(16):
            if a == b: continue
            code = np.where(p==a, 2, np.where(p==b, 1, 0))
            roles[f'o{a}_v{b}'] = code
            count = np.bincount(code, minlength=3)
            assert list(count) == ([520,40,40] if b else [560,0,40])
            row = [a, b, *count]
            for col in ['person','record','block_imu','block_high']:
                groups = [set(d.loc[code==i,col]) for i in range(3)]
                conflicts = sum(len(x & y) for x,y in combinations(groups, 2))
                assert not conflicts
                row.append(conflicts)
            checks.append(row)
    manifest = pd.concat([manifest, pd.DataFrame(roles)], axis=1)
    freeze('roles.csv', manifest)
    freeze('isolation.csv',pd.DataFrame(checks, columns='outer inner train validation test person_overlap record_overlap imu_overlap high_overlap'.split()))
    return d, pd.read_csv(HERE/'roles.csv')


def windows(d):
    a = aligned(d, 'imu')[:,:,:3].reshape(600,3,300,3)
    sound = spectral(aligned(d,'high').reshape(600,3,300,76))
    x = np.stack([np.concatenate([motion, sound],axis=-1)
                  for motion in (features(a),features(a-a.mean(axis=-2,keepdims=True)))])
    with np.load(CACHE/'features.npz') as z:
        np.testing.assert_array_equal(z['keys'], d[KEY])
        np.testing.assert_array_equal(z['record'], d.record)
        for m,name in enumerate(METHODS):
            np.testing.assert_array_equal(x[m,:,:,:32], z[name])
            np.testing.assert_array_equal(x[m,:,:,32:], z['sound'])
    assert x.shape == (2,600,3,336) and np.isfinite(x).all()
    return x


def init(x,y,roles):
    global X,Y,R,LIMIT
    LIMIT = threadpool_limits(1)
    X,Y,R = x,y,roles


def predict(job):
    a,b,m,s = job
    ab,ba = R[f'o{a}_v{b}'].to_numpy(),R[f'o{b}_v{a}'].to_numpy()
    train = ab == 0
    assert np.array_equal(train, ba==0) and np.array_equal(ab==1, ba==2) and np.array_equal(ba==1, ab==2)
    x = X[m]
    model = estimator('leaf1', SEEDS[s]).fit(x[train].reshape(1560,336), np.repeat(Y[train],3))
    result = model.predict(x[~train].reshape(240,336)).reshape(80,3)
    return job,result[ab[~train]==1],result[ba[~train]==1]


def main():
    d,r = plan()
    print('Recorded 225 assignments before windowing', flush=True)
    x = windows(d)
    print('Natural features match archive', flush=True)
    p = np.full((15,2,len(SEEDS),600,3),-1,np.int8)
    jobs = [(a,b,m,s) for (a,b),m,s in product(combinations(PEOPLE,2),range(2),range(len(SEEDS)))]
    with ProcessPoolExecutor(max_workers=4, initializer=init, initargs=(x,d.class_id.to_numpy(),r)) as pool:
        for j,((a,b,m,s),ab,ba) in enumerate(pool.map(predict,jobs,chunksize=3),1):
            for outer,inner,result in [(a,b,ab),(b,a,ba)]:
                mask = r[f'o{outer}_v{inner}'].to_numpy()==1
                target = p[outer-1,m,s]
                assert (target[mask]==-1).all()
                target[mask] = result
            if j%240==0: print(j,'of',len(jobs),flush=True)
    rows = []
    for a in PEOPLE:
        q = p[a-1]
        keep = r[f'o{a}_v0'].to_numpy()==0
        assert (q[:,:,~keep]==-1).all()
        v = scores(np.repeat(d.class_id[keep].to_numpy(),3),q[:,:,keep].reshape(2,len(SEEDS),-1),20).mean(axis=1)
        rows.append([a,*v[0],*v[1],v[0,0]-v[1,0],METHODS[v[:,0].argmax()]])
    c = pd.DataFrame(rows, columns='outer raw_f1 raw_acc center_f1 center_acc gap selected'.split())
    freeze('choices.csv',c)
    np.savez_compressed(HERE/'inner.npz',pred=p,record=d.record.to_numpy(),person=d.person.to_numpy(),
                        seeds=SEEDS,methods=METHODS)
    print(c.round(4).to_string(index=False))


if __name__=='__main__':
    main()
