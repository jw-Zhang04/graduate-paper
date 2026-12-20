"""Complete two-second windows, mapped back to the exact previous study samples."""
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from baseline import ROOT, data
from inputs import MOT, RAW
import windows

OUT = HERE/"results"
SETS = ("USC", "MOT", "PAMAP2", "REALDISP")


def trials(ds, original, *, with_gyro=False):
    rows, waves = [], []
    stride = 200 if ds == "USC" else 100
    with ZipFile(ROOT.parents[1]/"data"/RAW[ds]) as z:
        for (p,y,t),g in original.groupby(["person","y","trial"]):
            if ds == "USC":
                m = loadmat(BytesIO(z.read(f"USC-HAD/Subject{p}/a{y+1}t{t}.mat")),squeeze_me=True)
                assert (int(m["subject"]),int(m.get("activity_number",m.get("activity_numbr"))),int(m["trial"])) == (p,y+1,t)
                a = m["sensor_readings"][:,:3]
            else:
                a0 = pd.read_csv(z.open(f"A_DeviceMotion_data/{MOT[y][0]}_{t}/sub_{p}.csv"))
                a = sum(a0[[f"{k}.{c}" for c in "xyz"]].to_numpy() for k in ("gravity","userAcceleration"))
                if with_gyro:
                    np.testing.assert_array_equal(a0.iloc[:,0],np.arange(len(a0)))
                    a = np.c_[a,a0[[f"rotationRate.{c}" for c in "xyz"]].to_numpy()]
            # Align the grid to both legacy test windows, even on USC's centered trials.
            offset = int(g.start.min()) % stride
            for i in range(offset, len(a)-stride+1, stride):
                w = a[i:i+stride]
                waves.append(w.reshape(100,2,3).mean(1) if stride==200 else w)
                rows.append((p,y,t,i))
    return pd.DataFrame(rows,columns=["person","y","trial","start"]), np.stack(waves).astype("float32")


def build(ds, *, verify=False):
    old, raw = data(ds)
    if ds in ("USC","MOT"):
        d,x = trials(ds,old)
    elif ds == "PAMAP2":
        from fit import windows as pam_windows
        d,x = pam_windows(write=False, uncapped=True)
    else:
        rows, waves = [], []
        with ZipFile(windows.RAW) as z:
            for p in sorted(old.person.unique()):
                ii,xx,_,_ = windows.recording(z,f"subject{p}_ideal.log",p,0,uncapped=True)
                rows.extend(ii)
                waves.extend(xx)
        d = pd.DataFrame(rows,columns="person fold y start time_us".split())
        x = np.stack(waves)
    keys = ["person","y","trial","start"] if "trial" in old else ["person","y","start"]
    d = d[keys].copy()
    x = np.ascontiguousarray(x[:,:,:3])
    assert np.isfinite(x).all() and x.shape==(len(d),100,3)
    assert not d.duplicated(keys).any() and not old.duplicated(keys).any()
    idx = pd.MultiIndex.from_frame(d).get_indexer(pd.MultiIndex.from_frame(old[keys]))
    assert (idx>=0).all()
    np.testing.assert_array_equal(x[idx], raw[:,:,:3])
    assert set(zip(d.person,d.y))==set(zip(old.person,old.y))
    gap = d.sort_values("start").groupby(keys[:-1]).start.diff().dropna()
    assert gap.ge(200 if ds in ("USC","PAMAP2") else 100).all()
    d["old_row"] = -1
    d.loc[idx,"old_row"] = np.arange(len(old))
    d["score"] = False
    d.loc[idx[old["eval"].to_numpy()] if old["eval"].any() else idx,"score"] = True
    d["restricted"] = False
    d.loc[idx[~old["eval"].to_numpy()],"restricted"] = True
    d["old_fold"] = d.person.map(old.groupby("person").fold.first())
    if ds == "PAMAP2":
        d["fold"] = d.old_fold
    else:
        groups = np.array_split(np.random.default_rng(20261220).permutation(sorted(old.person.unique())),4)
        d["fold"] = d.person.map({p:i for i,people in enumerate(groups) for p in people})
    for view in (d,d[d.restricted],d[d.score]):
        assert pd.crosstab(view.y,view.fold).gt(0).sum(axis=1).min()>=3
        assert view.person.nunique()==old.person.nunique()
    _, dup = np.unique(x.reshape(len(d),-1),axis=0,return_inverse=True)
    assert d.groupby(dup).person.nunique().max()==1
    path = OUT/ds
    if verify:
        pd.testing.assert_frame_equal(d,pd.read_csv(path/"index.csv.gz"))
    else:
        path.mkdir(parents=True,exist_ok=True)
        d.to_csv(path/"index.csv.gz",index=False)
    print(ds,"old train / indexed / dense / scored",int(d.restricted.sum()),len(old),len(d),
          int(d.score.sum()),"folds",d.groupby("fold").person.nunique().to_list(),flush=True)
    return d,x


if __name__ == "__main__":
    for name in sys.argv[1:] or SETS:
        build(name)
