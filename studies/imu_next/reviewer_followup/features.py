"""Re-extract at sensor level. Keep the extra feature arrays in the existing private cache."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
M=P.parent/'partial_choice_20261212'
CACHE=M.parents[4]/'data'/'ExtraSensory_intake'
ROOT=CACHE/M.name
sys.path.insert(0,str(P.parent))
from classifier.extract import feature_function,G
from fixed_train_audio_20261202.experiment import window_values

def init():
    global extract
    extract=feature_function(CACHE)

def compute(row):
    person,timestamp,platform=row
    x=np.loadtxt(ROOT/'raw'/f'{person:02}_{int(timestamp)}_acc.dat')
    out=[]
    for j in range(3):
        g=window_values(x,j)/(G if platform=='android' else 1.)
        a=pd.DataFrame(g,columns=['X','Y','Z'])
        batch=[a,a-a.mean()]
        if platform=='android':
            batch.extend(a*s for s in (2,4,8,G))
        out.append([extract(v,0,80).iloc[0].to_numpy() for v in batch])
    return np.asarray(out,np.float32).transpose(1,0,2)

if __name__=='__main__':
    d=pd.read_csv(M/'records.csv').query("part=='dev'")
    r=pd.read_csv(ROOT/'manifest.csv').query("part=='dev' and qc=='ok'").set_index('record').loc[d.record]
    np.testing.assert_array_equal(d.person,r.person)
    z=np.load(ROOT/'dev.npz')
    np.testing.assert_array_equal(d.record,z['record'])
    g=z['acc'][:,1]
    features=np.repeat(g[None],4,axis=0)
    with ProcessPoolExecutor(7,initializer=init) as ex:
        for i,v in enumerate(ex.map(compute,r[['person','timestamp','platform']].itertuples(index=False,name=None),chunksize=6)):
            np.testing.assert_allclose(v[0],g[i],rtol=1e-6,atol=1e-6)
            features[0,i]=v[1]
            if len(v)>2:
                features[1:,i]=v[2:5]
                np.testing.assert_allclose(v[5],z['acc'][i,0],rtol=1e-5,atol=1e-5)
    assert np.isfinite(features).all()
    np.savez_compressed(ROOT/'reviewer_actions.npz',record=z['record'],features=features)
    print('Verified against g and native',features.shape)
