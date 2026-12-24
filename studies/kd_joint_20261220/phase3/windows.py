"""Select complete two-second windows without crossing a recording, clock break or label."""
from pathlib import Path
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
RAW = HERE.parents[2]/"data"/"REALDISP.zip"


def recording(z, filename, person, fold, *, uncapped=False):
    # Block 8, columns 94..99. The UCI page and bundled manual disagree on location.
    with z.open(filename) as src:
        rec = pd.read_csv(src,sep="\t",header=None,usecols=[0,1,*range(93,99),119])
    time = rec[0].to_numpy()*1_000_000+rec[1].to_numpy()
    labels = rec[119].to_numpy()
    assert np.isin(labels,np.arange(34)).all()
    wave = rec.loc[:,93:98].to_numpy(dtype="float32")
    bad = ~np.isfinite(wave).all(1) | (np.linalg.norm(wave[:,:3],axis=1)==0)
    y = np.where(bad,0,labels).astype(int)
    clock = np.diff(time)!=20000
    cuts = np.r_[0,np.flatnonzero(clock|(np.diff(y)!=0))+1,len(y)]
    starts = [[] for _ in range(34)]
    for a,b in zip(cuts[:-1],cuts[1:]):
        if y[a]:
            starts[y[a]].extend(range(a,b-99,100))
    index, data, cells = [],[],[]
    for label in range(1,34):
        n = len(starts[label])
        count = n if uncapped else (min(n,4) if n>=2 else 0)
        cells.append((person,fold,label,int((labels==label).sum()),n,count))
        for i in np.linspace(0,n-1,count).round().astype(int):
            a = starts[label][i]
            assert (y[a:a+100]==label).all() and not clock[a:a+99].any()
            index.append((person,fold,label-1,a,int(time[a])))
            data.append(wave[a:a+100].copy())
    assert len(index)>0 and (np.diff(sorted(t[3] for t in index))>=100).all()
    audit = (person,fold,filename,len(y),clock.sum(),bad.sum(),len(index))
    return index,data,cells,audit


def main():
    OUT.mkdir(exist_ok=True)
    rows, waves, counts, records = [],[],[],[]
    with ZipFile(RAW) as z:
        files = {int(m[1]):n for n in z.namelist() if (m:=re.fullmatch(r"subject(\d+)_ideal\.log",n))}
        assert sorted(files)==list(range(1,18)), sorted(files)
        groups = np.array_split(np.random.default_rng(20261220).permutation(sorted(files)),6)
        folds = {p:h for h,people in enumerate(groups) for p in people}
        for p in sorted(files):
            ii,xx,cc,stats = recording(z,files[p],p,folds[p])
            print("subject, fold, file, rows, clock breaks, bad rows, windows",stats,flush=True)
            rows.extend(ii)
            waves.extend(xx)
            counts.extend(cc)
            records.append(stats)
    d = pd.DataFrame(rows,columns="person fold y start time_us".split())
    x = np.stack(waves)
    cells = pd.DataFrame(counts,columns="person fold label samples eligible selected".split())
    assert d.groupby("person").fold.nunique().eq(1).all()
    assert d.y.nunique()==33 and np.isfinite(x).all() and x.shape==(len(d),100,6)
    assert d.groupby(["person","y"]).size().between(2,4).all()
    _,groups = np.unique(x.reshape(len(d),-1),axis=0,return_inverse=True)
    assert d.groupby(groups).person.nunique().max()==1, "identical windows across people"
    support = pd.crosstab(d.y,d.fold).gt(0).sum(1)
    print("folds containing each class",support.to_dict(),flush=True)
    print("person-class counts",cells.selected.value_counts().to_dict(),flush=True)
    d.to_csv(OUT/"index.csv",index=False)
    cells.to_csv(OUT/"coverage.csv",index=False)
    pd.DataFrame(records,columns="person fold file rows clock_breaks invalid windows".split()).to_csv(
        OUT/"recordings.csv",index=False)
    assert support.min()>=5, "check class support before fitting the deepest teacher submodels"
    np.save(OUT/"windows.npy",x,allow_pickle=False)


if __name__=="__main__":
    main()
