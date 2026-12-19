"""Align sensors strictly on actor, activity and session, never original row order."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from fetch import F,CACHE
from inventory import KEY,FRAME
sys.path.insert(0,str(F.parent))
from usc.prepare_usc import features


def aligned(d,name):
    with np.load(CACHE/(name+'_central.npz')) as z:
        slots=d['block_'+name].to_numpy(int)
        np.testing.assert_array_equal(z['keys'][slots],d[KEY].to_numpy())
        x=z['x'][slots]
    assert np.isfinite(x).all() and x.shape[:2]==(len(d),3*FRAME)
    return x


def duplicates(name,x):
    # Any common stretch of 50 identical consecutive rows, including off-grid
    # occurrences, must have identical first and last values in these channels.
    width=50
    v=x[:,:,[0,x.shape[-1]//2,-1]]
    rough=np.concatenate([v[:,:1-width],v[:,width-1:]],axis=2)
    flat=rough.reshape(-1,6)
    order=np.lexsort(flat.T)
    diff=np.flatnonzero((flat[order[:-1]]==flat[order[1:]]).all(1))
    runs=np.split(diff,np.flatnonzero(np.diff(diff)>1)+1)
    pairs={}
    for m in runs:
        if not len(m): continue
        rows=order[m[0]:m[-1]+2]
        rec,pos=np.divmod(rows,rough.shape[1])
        for i in range(len(rows)-1):
            for j in np.flatnonzero(rec[i+1:]!=rec[i])+i+1:
                a,b=sorted([(rec[i],pos[i]),(rec[j],pos[j])])
                key=a[0],b[0]
                if key in pairs: continue
                if np.array_equal(x[a[0],a[1]:a[1]+width],x[b[0],b[1]:b[1]+width]):
                    pairs[key]=[name,*a,*b,width]
    return list(pairs.values())


def spectral(a):
    return np.concatenate([a.mean(-2),a.std(-2),a.min(-2),a.max(-2)],axis=-1).astype(np.float32)


def main():
    d=pd.read_csv(F/'records.csv')
    assert d.eligible.eq(1).all() and not d.duplicated(KEY).any()
    np.testing.assert_array_equal(d.record,np.arange(len(d)))
    assert d.n_rows_imu.eq(d.n_rows_high).all() and d.start_imu.eq(d.start_high).all()
    accel=aligned(d,'imu')[:,:,:3]
    audio=aligned(d,'high')
    dup=duplicates('accel',accel)+duplicates('high',audio)
    found=pd.DataFrame(dup,columns='signal first pos_first second pos_second equal_rows'.split())
    found.to_csv(F/'overlap.csv',index=False)
    assert not dup, 'Inspect exact source matches before fitting'
    mot=accel.reshape(len(d),3,FRAME,3)
    ordinary=features(mot)
    centered=features(mot-mot.mean(-2,keepdims=True))
    context=spectral(audio.reshape(len(d),3,FRAME,76))
    shift=spectral(np.stack([audio[:,FRAME-1:2*FRAME-1],audio[:,FRAME+1:2*FRAME+1]],axis=1))
    assert shift.shape==(len(d),2,304)
    vals={'raw':ordinary,'center':centered,'sound':context,'shift':shift}
    for name,a in vals.items():
        assert np.isfinite(a).all()
        u=a.reshape(-1,a.shape[-1])
        print(name,a.shape,'unique',len(np.unique(u,axis=0)),'of',len(u))
    np.savez_compressed(CACHE/'features.npz',record=d.record.to_numpy(),keys=d[KEY].to_numpy(),**vals)


if __name__=='__main__':
    main()
