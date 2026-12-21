"""External phone replication. Both modalities use only samples inside each two-second window."""
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from train_width import OUT, pools, run
from run import build_targets

DEST = OUT/"WISDM"
ACT = "ABCDE"
SEC = 1_000_000_000
GRID = np.arange(100)*(SEC//50)


def stream(z, person, sensor):
    path = f"wisdm-dataset/raw/phone/{sensor}/data_{person}_{sensor}_phone.txt"
    raw = z.read(path).replace(b";",b"")
    d = pd.read_csv(BytesIO(raw),names=["id","act","time","x","y","z"])
    assert d.id.eq(person).all()
    return {a:g[["time","x","y","z"]] for a,g in d[d.act.isin(list(ACT))].groupby("act")}


def signal(t,xyz,start):
    i,j = np.searchsorted(t,[start,start+2*SEC])
    offset = t[i:j]-start
    if j-i<32 or np.diff(offset,prepend=0,append=2*SEC).max()>150_000_000:
        return None
    return np.stack([np.interp(GRID,offset,v) for v in xyz[i:j].T],axis=1)


def build():
    rows, windows, audit = [], [], []
    with ZipFile(pools.ROOT.parents[1]/"data"/"WISDM_507.zip") as z:
        for p in range(1600,1651):
            acc,gyro = [stream(z,p,s) for s in ("accel","gyro")]
            assert set(acc)==set(gyro)
            eligible = set(acc)==set(ACT)
            for y,a in enumerate(ACT):
                if a not in acc:
                    audit.append((p,a,False,0,0,0,0,None,None,0,0))
                    continue
                x,g = acc[a].drop_duplicates(),gyro[a].drop_duplicates()
                ta,tg = x.time.to_numpy(),g.time.to_numpy()
                assert np.all(np.diff(ta)>0) and np.all(np.diff(tg)>0)
                lo,hi = max(ta[0],tg[0]),min(ta[-1],tg[-1])
                count = (hi-lo)//(2*SEC)
                accepted = 0
                if eligible:
                    va,vg = x.values[:,1:],g.values[:,1:]
                    for i in range(count):
                        t = lo+i*2*SEC
                        v = signal(ta,va,t)
                        w = signal(tg,vg,t)
                        if v is not None and w is not None:
                            rows.append((p,y,i))
                            windows.append(np.c_[v,w])
                            accepted += 1
                audit.append((p,a,eligible,len(x),len(g),len(acc[a])-len(x),len(gyro[a])-len(g),
                              np.median(np.diff(ta))/1e6,np.median(np.diff(tg))/1e6,count,accepted))
    columns = "person act eligible n_acc n_gyro dup_acc dup_gyro acc_ms gyro_ms possible valid"
    info = pd.DataFrame(audit,columns=columns.split())
    d = pd.DataFrame(rows,columns=["person","y","window"])
    groups = np.array_split(np.random.default_rng(20261220).permutation(sorted(d.person.unique())),4)
    d["fold"] = d.person.map({p:h for h,people in enumerate(groups) for p in people})
    raw = np.stack(windows).astype("float32")
    assert raw.shape==(len(d),100,6) and np.isfinite(raw).all()
    assert d.groupby("fold").person.nunique().tolist()==[12]*4 and d.groupby("person").y.nunique().eq(5).all()
    assert not d.duplicated().any()
    _,group = np.unique(raw[:,:,:3].reshape(len(d),-1),axis=0,return_inverse=True)
    assert d.groupby(group).person.nunique().max()==1
    return d,raw,info


if __name__=="__main__":
    d,raw,info = build()
    DEST.mkdir(exist_ok=True,parents=True)
    info.to_csv(DEST/"recordings.csv",index=False)
    d.to_csv(DEST/"index.csv.gz",index=False)
    print(len(d),d.groupby("fold").size().tolist(),info[["dup_acc","dup_gyro"]].sum().to_dict(),flush=True)
    targets = build_targets(d.assign(**{"eval":False}),raw,DEST)
    run("WISDM",d,raw,targets,{h:(600,900) for h in range(4)},600,DEST)
