"""Check sources, reject a mixed-person fold, replay representative first seeds."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np
import nested
from phone_common import HERE, PRIVATE, OLD, SEEDS, FINAL, METHODS, fit_seeds
from design import meta
from coverage import HISTORY, inputs


def main():
    d = pd.read_csv(PRIVATE/'manifest.csv')
    original = pd.read_csv(HERE/'roles.csv')
    with TemporaryDirectory() as temp:
        nested.HERE = Path(temp)
        pd.testing.assert_frame_equal(nested.plan(d), original)
        pd.testing.assert_frame_equal(pd.read_csv(Path(temp)/'audit.csv'),pd.read_csv(HERE/'audit.csv'))
        changed = d.copy()
        changed.loc[0,'uid'] = d.uid[d.fold!=d.fold.iloc[0]].iloc[0]
        try:
            nested.plan(changed)
        except AssertionError:
            print('Mismatched source rejected before cutting')
        else:
            raise AssertionError('Wrong source accepted')
        nested.HERE = HERE
    dev,test = meta('dev'),meta('locked')
    hist = pd.read_csv(HERE.parents[1]/'archive.csv')
    h = inputs(HISTORY/'features.npz',hist)
    x = inputs(PRIVATE/'dev.npz',dev)
    t = inputs(PRIVATE/'locked.npz',test)
    y = dev.class_id.to_numpy()
    g = METHODS.index('common_g')
    with np.load(HERE/'outer.npz') as z, np.load(HERE/'inner.npz') as q, np.load(HERE/'coverage.npz') as v:
        inner,outer,expanded = q['pred'][:,g,0], z['pred'][g,0],v['pred'][0]
    tasks, expected = [], []
    def replay(a,b,c,seed,ref):
        tasks.append((a.reshape(-1,119),np.repeat(b,3),c.reshape(-1,119),[seed]))
        expected.append(ref.ravel())
    for f in range(5):
        a,b = dev.fold.ne(f).to_numpy(),test.fold.eq(f).to_numpy()
        j = dev.fold.eq((f+1)%5).to_numpy()
        replay(x[a & ~j],y[a & ~j],x[j],SEEDS[0],inner[f,j])
        replay(x[a],y[a],t[b],FINAL[0],outer[b])
        k = hist.fold.ne(f).to_numpy()
        replay(np.concatenate([x[a],h[k]]),np.r_[y[a],hist.class_id[k].to_numpy()],
               t[b],FINAL[0],expanded[b])
    with ProcessPoolExecutor(max_workers=3) as pool:
        for pred,ref in zip(pool.map(fit_seeds,tasks),expected):
            np.testing.assert_array_equal(pred[0],ref)
    print('Verified',len(tasks),'replayed fits,',sum(map(len,expected)),'decisions')


if __name__=='__main__':
    main()
