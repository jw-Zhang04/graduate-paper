"""Private cache. Recompute direction-restored motion with the original window and feature code."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
G=P.parent/'generalization_20261212'
M=P.parent/'partial_choice_20261212'
CACHE=M.parents[4]/'data'/'ExtraSensory_intake'
ROOT=CACHE/M.name
HIST=CACHE/G.name/'archive'
OUT=CACHE/P.name

def init():
    global feature,window
    sys.path.insert(0,str(P.parent))
    from classifier.extract import feature_function
    from fixed_train_audio_20261202.experiment import window_values
    feature=feature_function(CACHE)
    window=window_values

def restored(x):
    mu=x.mean(axis=-2,keepdims=True)
    norm=np.linalg.norm(mu,axis=-1,keepdims=True)
    assert norm.min()>1e-6
    result=x-mu+mu/norm
    np.testing.assert_allclose(np.linalg.norm(result.mean(axis=-2),axis=-1),1,atol=1e-8)
    np.testing.assert_allclose(result.std(axis=-2),x.std(axis=-2),atol=1e-9)
    return result

def motion(row):
    path,person,ts,platform,dev=row
    a=np.loadtxt(path/f'{person:02}_{int(ts)}_acc.dat')
    out=[]
    for j in range(3):
        x=window(a,j)/(9.80665 if platform=='android' else 1.)
        inputs=[x,x-x.mean(0)]
        if dev: inputs.append(restored(x))
        out.append([feature(pd.DataFrame(v,columns=list('XYZ')),0,80).to_numpy()[0] for v in inputs])
    return np.asarray(out,np.float32).transpose(1,0,2)

def main():
    OUT.mkdir(exist_ok=True)
    orig=pd.read_csv(ROOT/'manifest.csv')
    hist=pd.read_csv(HIST/'qc.csv').query("qc=='ok'")
    other=pd.read_csv(ROOT/'transfer/qc.csv').query("qc=='ok'")
    rows=pd.concat([orig,hist,other],ignore_index=True)
    assert not rows.duplicated(['uid','timestamp']).any()
    assert rows.groupby('person').uid.nunique().max()==rows.groupby('uid').person.nunique().max()==1
    assert rows.groupby('uid').fold.nunique().max()==1
    assert rows.groupby('class_id').label.nunique().max()==1
    q=pd.read_csv(G/'p1/history_roles.csv')
    key=lambda t:pd.MultiIndex.from_frame(t[['uid','bout']])
    np.testing.assert_array_equal(~key(hist).isin(key(orig[orig.part=='dev'])),q.add_to_diagnostic)
    with ProcessPoolExecutor(8,initializer=init) as pool:
        for name,data,folder,source in [
            ('dev',orig[orig.part=='dev'],ROOT/'raw',ROOT/'dev.npz'),
            ('hist',hist,CACHE/'attoumi_raw',HIST/'features.npz'),
            ('locked',orig[orig.part=='locked'],ROOT/'raw',ROOT/'locked.npz'),
            ('transfer',other,ROOT/'transfer/raw',ROOT/'transfer/natural.npz')]:
            z=np.load(source)
            np.testing.assert_array_equal(z['record'],data.record)
            args=[(folder,r.person,r.timestamp,r.platform,name=='dev') for r in data.itertuples()]
            acc=np.stack(list(pool.map(motion,args,chunksize=6)),axis=1)
            np.testing.assert_allclose(acc[0],z['acc'][:,1],rtol=1e-6,atol=1e-6)
            if name=='dev':
                np.testing.assert_array_equal(acc[1],np.load(ROOT/'reviewer_actions.npz')['features'][0])
            assert np.isfinite(acc).all()
            np.savez_compressed(OUT/f'{name}.npz',record=z['record'],acc=acc[1:])
            print(name,acc.shape,flush=True)
    sys.path.insert(0,str(G/'usc'))
    from prepare_usc import original,features
    d,raw,_=original()
    x=raw[:,:,:3].reshape(len(d),3,200,3)
    np.testing.assert_array_equal(features(x),np.load(CACHE/G.name/'usc.npz')['x'][0,:,:,:32])
    np.savez_compressed(OUT/'usc.npz',record=d.record,acc=features(restored(x)))
    print('USC',x.shape,flush=True)
if __name__=='__main__':main()
