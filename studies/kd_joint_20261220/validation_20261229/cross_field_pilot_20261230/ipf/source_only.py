"""Read selected person IDs before parsing label-bearing manifests. Reconstruct signals on these IDs only.
AICOS sensor npz is an inseparable container: read source slices of sensor-only arrays, not untouched labels.
"""
import io, subprocess, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def select_rows(path, people):
    ids=pd.read_csv(path,usecols=['person']).person
    take=ids.isin(people).to_numpy()
    ix=np.flatnonzero(take)
    # pandas receives only the header and selected source rows, preserving historical order.
    part=pd.read_csv(path,skiprows=(np.flatnonzero(~take)+1).tolist())
    np.testing.assert_array_equal(part.person,ids.iloc[ix])
    if set(part.person)!=set(people): raise ValueError(('unexpected participants',path))
    return part,ix

def inputs(ds, pr):
    vt=pr.vt; G=pr.tc.data.__globals__['inputs'].__globals__
    home=pr.HERE.parent
    folds=pd.read_csv(home/'mechanism_20261222/projection/boundary/matched/folds.csv')
    mapping=folds.loc[(folds.ds==ds)&(folds.fold!=0)].set_index('person').fold
    assert set(mapping)=={1,2,3} and mapping.index.is_unique
    loc=home/'independent_20261222/results' if ds=='AICOS' else home/'selection/results'/ds
    ext='.csv' if ds=='AICOS' else '.csv.gz'
    (d,ix),(ev,jx)=(select_rows(loc/(s+ext),mapping.index) for s in ['train','evaluation'])
    for frame in (d,ev):
        frame['fold']=frame.person.map(mapping)
        assert not frame.fold.eq(0).any()
    if ds=='AICOS':
        arch=pr.tc.data.__globals__['ARCHIVE']/'independent_20261222.tar.zst'
        member=(loc/'signals.npz').relative_to(home.parents[1]).as_posix()
        b=subprocess.check_output(['tar.exe','-xOf',str(arch),member])
        with np.load(io.BytesIO(b),allow_pickle=False) as s:
            raw=s['six'][ix];a=s['acc'][jx]
        np.testing.assert_array_equal(raw[:,:,:3],a[ev.paired.to_numpy()])
    elif ds=='MOT':
        g,raw=G['pools'].trials(ds,d,with_gyro=True); pd.testing.assert_frame_equal(g,d[g.columns])
        idx=pd.MultiIndex.from_frame(g).get_indexer(pd.MultiIndex.from_frame(ev[g.columns]))
        assert min(idx)>=0
        a=raw[idx,:,:3]
    elif ds=='KU':
        raw=np.empty((len(d),100,6),dtype='f');a=np.empty((len(ev),100,3),dtype='f')
        with zipfile.ZipFile(G['KU_FILE']) as z:
            paths={s.rsplit('/',1)[-1]:s for s in z.namelist() if s.endswith('.csv') and int(s.rsplit('/',1)[-1].split('_')[0]) in mapping.index}
            for f in sorted(set(ev.file)|set(d.file)):
                e=ev[ev.file==f];p=d[d.file==f]
                arr=pd.read_csv(z.open(paths[f]),header=None,usecols=range(8)).to_numpy()
                ta,x=G['ku_stream'](arr[:,:4]);tg,r=G['ku_stream'](arr[:,4:])
                for i,start in zip(e.index,e.start_ns): a[i]=G['wisdm'].signal(ta,x,start)
                for i,start in zip(p.index,p.start_ns):
                    raw[i]=np.c_[G['wisdm'].signal(ta,x,start),G['wisdm'].signal(tg,r,start)]
    elif ds=='WISDM':
        W=G['data'].__globals__['wisdm']; raw=np.empty((len(d),100,6),dtype='f');a=np.empty((len(ev),100,3),dtype='f')
        with zipfile.ZipFile(G['wisdm_accel'].SOURCE) as z:
            for person in mapping.index:
                accel=W.stream(z,person,'accel'); gyro=W.stream(z,person,'gyro')
                for y,c in enumerate(W.ACT):
                    av,gv=accel[c].drop_duplicates(),gyro[c].drop_duplicates()
                    ta,tg=av.time.to_numpy(),gv.time.to_numpy(); x,g=av.values[:,1:],gv.values[:,1:]
                    first=max(ta[0],tg[0]); rows=d[(d.person==person)&(d.y==y)]
                    for i,j in zip(rows.index, rows.window):
                        s=first+j*2*W.SEC
                        raw[i]=np.c_[W.signal(ta,x,s),W.signal(tg,g,s)]
                    rows=ev[(ev.person==person)&(ev.y==y)]
                    for i,s in zip(rows.index,rows.start_ns): a[i]=W.signal(ta,x,s)
    else: raise ValueError(ds)
    assert np.isfinite(raw).all() and np.isfinite(a).all()
    def norm(f,x):
        return pr.torch.from_numpy(vt.ce.worker_args(f.assign(**{'eval':False}),np.ascontiguousarray(x),{})[0])
    return d,raw,norm(d,raw),ev,norm(ev,a)
