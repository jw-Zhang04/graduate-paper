"""Read original USC-HAD files without extracting them. Only central windows are used."""
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat

U=Path(__file__).resolve().parent
sys.path.insert(0,str(U.parent))
from intake import ROOT, DATA, freeze_table

K=12
PATH=DATA/'USC-HAD.zip'
BAD={(14,3),(3,8),(5,8)}
ORDER=['raw200','center200','raw400','center400']


def features(x):
    assert x.shape[-1]==3
    v=np.concatenate([x,np.linalg.norm(x,axis=-1,keepdims=True)],axis=-1)
    q1,q2,q3=np.percentile(v,[25,50,75],axis=-2)
    return np.concatenate([v.mean(-2),v.std(-2),v.min(-2),v.max(-2),q1,q2,q3,
                           np.abs(np.diff(v,axis=-2)).mean(-2)],axis=-1).astype(np.float32)


def original():
    segments={}; rows=[]; flags=[]; dates={}
    with ZipFile(PATH) as z:
        for name in z.namelist():
            match=re.fullmatch(r'USC-HAD/Subject(\d+)/a(\d+)t(\d+)\.mat',name)
            if not match: continue
            person,label,trial=key=tuple(map(int,match.groups()))
            t=loadmat(BytesIO(z.read(name)),squeeze_me=True)
            assert int(t['subject'])==person
            activity=int(t.get('activity_number',t.get('activity_numbr')))
            repeat=int(t['trial'])
            dates.setdefault((person,label),set()).add(str(t['date']))
            if activity!=label or repeat!=trial or 'activity_number' not in t:
                flags.append([person,label,trial,activity,repeat,t['activity'],int('activity_number' not in t)])
            x=t['sensor_readings']
            assert key not in segments and x.shape[1]==6 and np.isfinite(x).all() and len(x)>=600
            segments[key]=x
        assert len(segments)==840
        assert {tuple(r[:2]) for r in flags if r[1]!=r[3] or r[2]!=r[4]}==BAD
        assert len(flags)==4
    # Verify exact multi-sample overlaps without using sensor values to select trials.
    a=segments[11,1,4]
    b=segments[11,1,5]
    assert np.array_equal(a[-400:],b[:400])
    assert len(a)//2+300<=len(a)-400 and len(b)//2-300>=400
    raw=[]
    for i,((p,y,t),x) in enumerate(sorted(segments.items())):
        lo=len(x)//2-300
        raw.append(x[lo:lo+600])
        rows.append([i,p,(p-1)%7,y-1,t,len(x),lo,'dev' if t<=3 else 'test',int((p,y) not in BAD)])
    d=pd.DataFrame(rows,columns='record person fold class_id trial samples start part include'.split())
    assert (d.groupby(['person','class_id']).size()==5).all()
    assert len(set(tuple(r) for r in d[['person','class_id','trial']].to_numpy()))==840
    assert len(d[d.include==1])==825
    print('Files',len(d),'points',d.samples.sum(),'max date fields per person-activity',max(map(len,dates.values())))
    freeze_table(U/'files.csv',d)
    f=pd.DataFrame(sorted(flags),columns='person path_activity path_trial field_activity field_trial name typo'.split())
    freeze_table(U/'conflicts.csv',f)
    return d,np.stack(raw),segments


def detect_shared(segments):
    # A run of at least 100 consecutive equal rows contains an anchor whose
    # index is a multiple of 50 and leaves at least 50 samples to check.
    keys=sorted(segments)
    x=np.concatenate([segments[k] for k in keys])
    lengths=np.array([len(segments[k]) for k in keys])
    starts=np.r_[0,lengths.cumsum()[:-1]]
    source=np.repeat(np.arange(len(keys)),lengths)
    pos=np.arange(len(x))-starts[source]
    order=np.lexsort(x.T)
    # Resolve every equal-row block by exact equality of the full six columns.
    s=x[order]
    eq=np.flatnonzero((s[1:]==s[:-1]).all(axis=1))
    runs=np.split(eq,np.flatnonzero(np.diff(eq)>1)+1)
    matches=set()
    for run in runs:
        if not len(run): continue
        ix=order[run[0]:run[-1]+2]
        for r in ix[(pos[ix]%50)==0]:
            a=source[r]
            for j in ix[source[ix]>a]:
                b=source[j]
                v,w=segments[keys[a]],segments[keys[b]]
                i,k=int(pos[r]),int(pos[j])
                if min(len(v)-i,len(w)-k)<50 or not np.array_equal(v[i:i+50],w[k:k+50]): continue
                left=0;right=50
                while i>left and k>left and np.array_equal(v[i-left-1],w[k-left-1]): left+=1
                while i+right<len(v) and k+right<len(w) and np.array_equal(v[i+right],w[k+right]): right+=1
                if left+right>=100: matches.add((a,b,i-left,k-left,left+right))
    out=pd.DataFrame(sorted(matches),columns='file1 file2 first1 first2 identical_samples'.split())
    freeze_table(U/'overlap.csv',out)
    assert matches=={(keys.index((11,1,4)),keys.index((11,1,5)),11600,0,400)}
    print(out.to_string(index=False))


def extract(raw):
    motion=raw[:,:,:3].reshape(len(raw),3,200,3)
    gyro=raw[:,:,3:]
    a=features(motion)
    b=features(motion-motion.mean(axis=-2,keepdims=True))
    g1=features(gyro.reshape(len(raw),3,200,3))
    g2=features(np.stack([gyro[:,t:t+400] for t in [0,100,200]],axis=1))
    xs=np.stack([np.concatenate([u,g],axis=-1) for g in [g1,g2] for u in [a,b]])
    assert xs.shape==(4,840,3,64) and np.isfinite(xs).all()
    # First and last windows each move 199 samples towards the center.
    shifted=features(np.stack([gyro[:,199:399],gyro[:,201:401]],axis=1))
    assert shifted.shape==(840,2,32)
    for x in xs:
        assert len(np.unique(x.reshape(-1,64),axis=0))==2520
    ROOT.mkdir(exist_ok=True)
    np.savez_compressed(ROOT/'usc.npz',x=xs,shifted=shifted)


def tables(whole=False):
    d=pd.read_csv(U/'files.csv')
    if not whole: d=d[d.include==1]
    tr=d[d.part=='dev'].reset_index(drop=True)
    te=d[d.part=='test'].reset_index(drop=True)
    assert tr.groupby(['person','class_id']).size().eq(3).all()
    assert te.groupby(['person','class_id']).size().eq(2).all()
    assert not set(tr.record)&set(te.record)
    return tr,te


def read(whole=False):
    tr,te=tables(whole)
    with np.load(ROOT/'usc.npz') as f:
        x=f['x']
        return tr,x[:,tr.record],te,x[:,te.record],f['shifted'][tr.record]


if __name__=='__main__':
    frame,raw,segments=original()
    detect_shared(segments)
    extract(raw)
    print('central features',read()[1].shape,read()[3].shape)
