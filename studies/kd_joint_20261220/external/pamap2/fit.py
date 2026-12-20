"""Locked PAMAP2 development repeat. Reuse the same teacher exclusion and student training code."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, repeat
from pathlib import Path
from time import monotonic
from zipfile import ZipFile
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
sys.path.insert(0,str(HERE.parents[1]/"phase1"))
from train import SEEDS, GRID, teachers, teacher_features, init_workers, worker_args, run
from inputs import ROOT, _ten

import numpy as np
import pandas as pd

PEOPLE = range(101,107)
ACTIVITIES = (1,2,3,4,5,6,7,12,13,16,17,24)
ARMS = ("CE","D","H","E")
PAIRED = SEEDS[:3]


def windows(write=True, *, uncapped=False):
    if write and uncapped:
        raise ValueError("The original PAMAP2 index is capped. Use write=False for all windows.")
    rows, waves, counts = [],[],[]
    with ZipFile(ROOT/"data/PAMAP2_Dataset.zip") as archive:
        for h,p in enumerate(PEOPLE):
            with archive.open(f"PAMAP2_Dataset/Protocol/subject{p}.dat") as f:
                data = pd.read_csv(f,header=None,sep=r"\s+",usecols=[0,1,4,5,6,10,11,12])
            time = data[0].to_numpy()
            labels = data[1].to_numpy()
            assert np.isfinite(time).all() and np.isin(labels,(0,*ACTIVITIES)).all()
            x = data.iloc[:,2:].to_numpy(dtype="float32")
            valid = np.isfinite(x).all(1) & (x[:,:3]!=0).any(1)
            y = np.where(valid,labels,0).astype(int)
            clock = ~np.isclose(np.diff(time),.01,rtol=0,atol=1e-8)
            cuts = np.r_[0,np.flatnonzero(clock | (np.diff(y)!=0))+1,len(y)]
            starts = {a:[] for a in ACTIVITIES}
            for i,j in zip(cuts,cuts[1:]):
                if y[i]:
                    starts[y[i]].extend(range(i,j-199,200))
            print(p,len(y),"rows,",clock.sum(),"clock breaks,",(~valid).sum(),"bad rows",flush=True)
            for a,ids in starts.items():
                counts.append((p,a,(labels==a).sum(),len(ids)))
                if len(ids)<2:
                    continue
                for i in (range(len(ids)) if uncapped else _ten(len(ids))):
                    k=ids[i]
                    assert (y[k:k+200]==a).all() and not clock[k:k+199].any()
                    rows.append((p,h,a,k,time[k]))
                    waves.append(x[k:k+200].reshape(100,2,6).mean(1))
    d = pd.DataFrame(rows,columns="person fold activity start time_s".split())
    support = d.groupby("activity").person.nunique()
    labels = support[support>=4].index.to_list()
    use = d.activity.isin(labels)
    x = np.stack(waves)[use]
    d = d[use].reset_index(drop=True)
    d["y"] = d.activity.map(dict(zip(labels,range(len(labels)))))
    cells = pd.DataFrame(counts,columns="person activity rows eligible".split())
    cells["selected"] = np.where(cells.activity.isin(labels)&(cells.eligible>=2),
                                 cells.eligible if uncapped else cells.eligible.clip(upper=10),0)
    np.testing.assert_array_equal(cells.selected,d.groupby(["person","activity"]).size()
                                  .reindex(pd.MultiIndex.from_frame(cells[["person","activity"]]),fill_value=0))
    assert sorted(d.person.unique())==list(PEOPLE) and (uncapped or len(d)<=720) and np.isfinite(x).all()
    assert d.sort_values("start").groupby("person").start.diff().dropna().ge(200).all()
    _,group = np.unique(x.reshape(len(x),-1),axis=0,return_inverse=True)
    assert d.groupby(group).person.nunique().max()==1
    if write:
        cells.to_csv(OUT/"coverage.csv",index=False)
        d.to_csv(OUT/"index.csv",index=False)
    print(len(d),"windows. Class support before filtering",support.to_dict(),flush=True)
    return d.assign(eval=False),x


def main():
    start = monotonic()
    OUT.mkdir(exist_ok=True)
    d,x = windows()
    hints,q,ledger = teachers(d,teacher_features(x),person_cv=True)
    pd.DataFrame(ledger,columns="excluded scored_fold fit_windows scored_windows".split()).to_csv(
        OUT/"teachers.csv",index=False)
    np.savez_compressed(OUT/"teachers.npz",reference=q,**{f"e_{h}":hints[h,] for h in d.fold.unique()})
    folds = range(len(PEOPLE))
    with ProcessPoolExecutor(3,initializer=init_workers,initargs=worker_args(d,x,hints)) as pool:
        jobs = [(held,s,None) for held in combinations(folds,2) for s in PAIRED]
        rows = []
        for n,(batch,_,_) in enumerate(pool.map(run,jobs,repeat(ARMS)),1):
            rows.extend(batch)
            if n%9==0:
                print(f"{monotonic()-start:.0f}s inner {n}/{len(jobs)}",flush=True)
        keys = "h v seed arm epoch".split()
        metrics = "train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows,columns=keys+metrics)
        assert (val.h!=val.v).all() and len(val)==len(jobs)*2*len(ARMS)*len(GRID)
        assert not val.duplicated(keys).any() and np.isfinite(val[metrics]).all().all()
        val.to_csv(OUT/"inner.csv.gz",index=False)
        curves = val.groupby(["h","arm","epoch"])[metrics].mean()
        selection = curves.val_nll.unstack().idxmin(axis=1).unstack()
        selection.to_csv(OUT/"selection.csv")
        print("inner NLL epochs",selection,flush=True)
        jobs = [((h,),s,selection.loc[h].to_dict()) for h in folds for s in PAIRED]
        z = np.full((len(PAIRED),len(ARMS),2,len(d),q.shape[1]),np.nan,dtype="float32")
        rows = []
        for job,(batch,pred,_) in zip(jobs,pool.map(run,jobs,repeat(ARMS)),strict=True):
            (h,),seed,_ = job
            rows.extend(batch)
            z[PAIRED.index(seed)][:,:,d.fold.to_numpy()==h,:] = np.asarray(pred)
    assert np.isfinite(z).all() and len(rows)==len(jobs)*len(ARMS)*len(GRID)
    pd.DataFrame(rows,columns="h seed arm epoch train_f1 train_nll".split()).to_csv(OUT/"fit.csv",index=False)
    np.savez_compressed(OUT/"predictions.npz",logits=z,methods=ARMS,seeds=PAIRED,
                        endpoints=["selected","30"],labels=d.y.to_numpy(),person=d.person.to_numpy())
    print(f"{monotonic()-start:.0f}s saved",z.shape,flush=True)


if __name__=="__main__":
    main()
