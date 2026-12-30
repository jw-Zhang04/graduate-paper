"""Rebuild true paired windows from raw releases. Use the existing training-window manifests, source only."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import os,sys
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
REPO=Path(os.getenv('HAR_REPO','.')).resolve()
ROOT=REPO/'studies/kd_joint_20261220'
DATA=Path(os.getenv('HAR_DATA',REPO/'data'))
CACHE=HERE/'tmp'
OUT=HERE/'results'
for d in (CACHE,OUT,OUT/'runs'):d.mkdir(exist_ok=True)
FILES={'AICOS':'AICOS-HAR_24304932_leg.zip','MOT':'MotionSense_A_DeviceMotion.zip','WISDM':'WISDM_507.zip','KU':'KU-HAR_v5_raw.zip'}
LABELS={'AICOS':'walk run up down sit stand','MOT':'down up walk run stand sit','WISDM':'walk run stairs sit stand','KU':'down up walk run stand sit'}
def interp(a,starts,scale=1.):
    t=np.rint(a[:,0]*scale).astype('int64')
    if np.any(np.diff(t)<0):
        idx=np.argsort(t,kind='stable');t=t[idx];a=a[idx]
    ts,ix,n=np.unique(t,return_index=True,return_counts=True)
    xyz=np.add.reduceat(a[:,1:4],ix,axis=0)/n[:,None]
    out=[]
    for start in starts:
        i,j=np.searchsorted(ts,[start,start+2000000000])
        ticks=ts[i:j]-start
        assert j-i>=32 and np.diff(ticks,prepend=0,append=2000000000).max()<=150000000,(start,j-i)
        out.append(np.stack([np.interp(np.arange(100)*20000000,ticks,c) for c in xyz[i:j].T],axis=1))
    return np.array(out)
def read(ds):
    folds=pd.read_csv(ROOT/'mechanism_20261222/projection/boundary/matched/folds.csv')
    t=pd.read_csv(ROOT/'independent_20261222/results/train.csv' if ds=='AICOS' else ROOT/'selection/results'/ds/'train.csv.gz')
    t['row']=np.arange(len(t))
    t['fold']=t.person.map(folds[folds.ds==ds].set_index('person').fold)
    assert not t.fold.isna().any()
    t=t[t.fold>0].reset_index(drop=True)
    t['device']=t.name.str.split('/').str[-1] if ds=='AICOS' else 'fixed'
    assert len(t)==dict(AICOS=1780,MOT=10529,WISDM=16017,KU=2698)[ds]
    assert t.groupby('person').y.nunique().eq(t.y.nunique()).all()
    x=np.full((len(t),100,6),np.nan,'f')
    with ZipFile(DATA/FILES[ds]) as z:
        if ds=='MOT':
            for (p,k,j),g in t.groupby(['person','y','trial']):
                act=('dws','ups','wlk','jog','std','sit')[k]
                f=pd.read_csv(z.open(f"A_DeviceMotion_data/{act}_{j}/sub_{p}.csv"))
                read3=lambda n:f[[n+'.'+u for u in 'xyz']].to_numpy()
                a=np.c_[read3('gravity')+read3('userAcceleration'),read3('rotationRate')]
                x[g.index]=a[g.start.to_numpy()[:,None]+np.arange(100)]
        if ds=='AICOS':
            for name,g in t.groupby('name'):
                for k,s in enumerate(['Accelerometer','Gyroscope']):
                    a=np.loadtxt(z.open(f'AICOS-HAR/{name}/{s}.txt'),delimiter=',')
                    x[g.index,:,k*3:(k+1)*3]=interp(a,g.start_ns)
        if ds=='KU':
            paths={(Path(v).name,int(v.split('/')[1].split('.')[0])):v for v in z.namelist() if v.endswith('.csv')}
            for (k,name),g in t.groupby(['y','file']):
                v=paths[name,(16,15,11,14,0,1)[k]]
                a=pd.read_csv(z.open(v),header=None,usecols=range(8)).to_numpy()
                for s in [0,1]:x[g.index,:,3*s:3*s+3]=interp(a[:,4*s:4*s+4],g.start_ns,1e9)
        if ds=='WISDM':
            for p,f in t.groupby('person'):
                frames=[]
                for s in ('accel','gyro'):
                    b=z.read(f'wisdm-dataset/raw/phone/{s}/data_{p}_{s}_phone.txt')
                    df=pd.read_csv(BytesIO(b.replace(b';',b'')),header=None)
                    assert df[0].eq(p).all()
                    frames.append(df)
                for k,g in f.groupby('y'):
                    a=[d.loc[d[1]=='ABCDE'[k],2:].drop_duplicates() for d in frames]
                    start=max(v.iloc[0,0] for v in a)
                    starts=start+g.window.to_numpy()*2000000000
                    for s in [0,1]:x[g.index,:,3*s:3*s+3]=interp(a[s].to_numpy(),starts)
    assert np.isfinite(x).all() and (np.sum(x[:,:,:3]**2,axis=(1,2))>0).all()
    return t[['row','person','fold','y','device']],x
def get(ds):
    p=CACHE/(ds+'.npz');q=CACHE/(ds+'.csv')
    if not p.exists():
        t,x=read(ds);t.to_csv(q,index=False);np.savez(p,x=x)
    return pd.read_csv(q),np.load(p)['x']
if __name__=='__main__':
    for ds in FILES:
        t,x=get(ds);print(ds,x.shape,t.person.nunique(),np.std(x[:,:,3:]),flush=True)

