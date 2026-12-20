"""Nested, person-held-out transfer on UTD-MHAD and one architecture bridge."""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from itertools import combinations
from pathlib import Path
import re
import sys
from time import monotonic
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"review_b25eccd"))
from group_test import SEEDS, init_workers, worker_args, run, project, make_targets, audit, kl, permute, match
from fit_projected import teachers, teacher_features, inputs, target_path, select, GRID
from train_hu import shared

ARMS = ("CE","D","H","E","Hu","P","R","Pm","Rm")


def load_utd():
    meta,signals = [],[]
    with ZipFile(ROOT.parents[1]/"data/UTD_MHAD_cache/Inertial.zip") as src:
        for name in sorted(src.namelist()):
            if not name.endswith(".mat"):
                continue
            a,u,t = map(int,re.fullmatch(r"Inertial/a(\d+)_s(\d+)_t(\d+)_inertial\.mat",name).groups())
            x = loadmat(BytesIO(src.read(name)))["d_iner"]
            start = (len(x)-100)//2
            assert x.shape[1]==6 and start>=0 and np.isfinite(x).all()
            meta.append((u,a-1,t,start,len(x),(u-1)%4,t>=3))
            signals.append(x[start:start+100])
    d = pd.DataFrame(meta,columns="person y trial start length fold eval".split())
    assert len(d)==861 and not d.duplicated(["person","y","trial"]).any()
    counts = d.groupby(["person","y","eval"]).size().unstack(fill_value=0)
    assert counts.shape==(216,2) and counts[False].eq(2).all() and counts[True].between(1,2).all()
    return d,np.stack(signals).astype("float32")


def recurrent(k):
    from torch import nn
    class Block(nn.GRU):
        def forward(self,x):
            # Adjacent time points packed together. Every input sample remains present.
            seq = x.transpose(1,2).reshape(len(x),25,12)
            return super().forward(seq)[0].transpose(1,2)
    return Block(12,20,batch_first=True),nn.Linear(40,k)


def prepare(ds, *, replay=False):
    d,x = load_utd() if ds=="UTD" else inputs(ds)
    assert d.groupby("person").fold.nunique().eq(1).all()
    assert d.groupby(["person","y","trial"])["eval"].nunique().eq(1).all()
    hints,ref,ledger = teachers(d,teacher_features(x))
    dest = OUT/ds
    dest.mkdir(exist_ok=True,parents=True)
    archive = {"e_"+"_".join(map(str,h)):e for h,e in hints.items()}
    if replay:
        pd.testing.assert_frame_equal(d,pd.read_csv(dest/"index.csv"))
        with np.load(dest/"targets.npz") as prev:
            for key,x0 in dict(reference=ref,**archive).items():
                np.testing.assert_array_equal(prev[key],x0)
    else:
        d.to_csv(dest/"index.csv",index=False)
        pd.DataFrame(ledger,columns="excluded scorer fit_n scored_n".split()).to_csv(dest/"teachers.csv",index=False)
        np.savez_compressed(dest/"targets.npz",reference=ref,**archive)
    if ds=="MOT":
        with np.load(target_path(ds,"tree")) as prior:
            for h in d.fold.unique():
                np.testing.assert_array_equal(hints[h,],prior[f"e_{h}"])
    for held,e in list(hints.items()):
        fit = d[~d["eval"] & ~d.fold.isin(held)]
        y,u = fit.y.to_numpy(),fit.person.to_numpy()
        p = project(e,y,u)
        audit(e,p,y,u)
        hints[held,"P"] = p
        hints[held,"Hu"] = shared(e,fit)[0]
    return d,worker_args(d,x,hints)


def train_cell(job):
    import train
    ds,arch,held,seed,pick,grid = job
    _,labels,person,fold,hints,_ = train.tensors
    mask = ~np.isin(fold,held)
    y,u,g = labels.numpy()[mask],person[mask],fold[mask]
    e,p = hints[held],hints[held,"P"]
    assert set(u).isdisjoint(person[~mask])
    tag = held[0] if len(held)==1 else 10+10*held[0]+held[1]
    v = permute(u,y,g,ds,tag,seed)
    r = project(e,y,v)
    audit(e,r,y,v)
    h = make_targets(y,u,e,np.random.default_rng(0))[0]["H"]
    cp,cr = kl(p,e),kl(r,e)
    pm,rm = p,r
    if cp>=cr:
        rm,alpha = match(r,h,e,cp)
        alias,src = "Pm","P"
    else:
        pm,alpha = match(p,h,e,cr)
        alias,src = "Rm","R"
    hints[held,"R"],hints[held,"Pm"],hints[held,"Rm"] = r,pm,rm
    assert abs(kl(pm,e)-kl(rm,e))<1e-10
    # Reuse the untouched side of the KL match only for identical checkpoints.
    reuse = pick is None or pick[alias]==pick[src]
    arms = tuple(a for a in ARMS if not reuse or a!=alias)
    rows,pred,_ = run((held,seed,pick),arms,student=recurrent if arch=="GRU" else None,grid=grid)
    col = 3 if pick is None else 2
    if reuse:
        rows += [(*row[:col],alias,*row[col+1:]) for row in rows if row[col]==src]
        if pick is not None:
            pred = [pred[arms.index(src if a==alias else a)] for a in ARMS]
    record = dict(held="_".join(map(str,held)),seed=seed,n=len(y),swapped=(v!=u).sum(),
                  KL_P=cp,KL_R=cr,KL_Pm=kl(pm,e),KL_Rm=kl(rm,e),alpha=alpha,reused=reuse)
    return rows,np.asarray(pred),record


def fit(ds,arch,d,args,workers,grid=GRID):
    dest = OUT/ds/(arch if grid==GRID else arch+"_long")
    dest.mkdir(exist_ok=True)
    folds = sorted(d.fold.unique())
    counts = d.groupby("fold").person.nunique()
    start = monotonic()
    print(ds,arch,"start",flush=True)
    matches = []
    with ProcessPoolExecutor(workers,initializer=init_workers,initargs=args) as pool:
        inner = [(ds,arch,pair,s,None,grid) for pair in combinations(folds,2) for s in SEEDS]
        rows = []
        for j,(record,_,m) in enumerate(pool.map(train_cell,inner),1):
            rows.extend(record)
            matches.append(m)
            if j%12==0:
                print(arch,"inner",j,len(inner),round(monotonic()-start,1),flush=True)
        cols = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows,columns=cols)
        assert len(val)==2*len(inner)*len(ARMS)*len(grid) and val.h.ne(val.v).all()
        assert not val.duplicated(cols[:5]).any() and np.isfinite(val[cols[5:]]).all().all()
        if grid!=GRID:
            old = pd.read_csv(OUT/ds/arch/"inner.csv.gz")
            pd.testing.assert_frame_equal(val[val.epoch<=30].reset_index(drop=True),old,atol=1e-10,rtol=0)
        val.to_csv(dest/"inner.csv.gz",index=False)
        curve,best = select(val,counts)
        pick = best.pivot(index="h",columns="arm",values="epoch")[list(ARMS)].loc[folds]
        pick.to_csv(dest/"selection.csv")
        curve.to_csv(dest/"curves.csv",index=False)
        jobs = [(ds,arch,(h,),s,pick.loc[h].to_dict(),grid) for h in folds for s in SEEDS]
        rows,blocks = [],[]
        for j,(record,pred,m) in enumerate(pool.map(train_cell,jobs),1):
            rows.extend(record)
            blocks.append(pred)
            matches.append(m)
            if j%6==0:
                print(arch,"outer",j,len(jobs),round(monotonic()-start,1),flush=True)
    train = pd.DataFrame(rows,columns="h seed arm epoch train_f1 train_nll".split())
    assert len(train)==len(jobs)*len(ARMS)*len(grid)
    train.to_csv(dest/"fit.csv.gz",index=False)
    pd.DataFrame(matches).to_csv(dest/"matches.csv",index=False)
    z = np.stack(blocks).reshape(len(folds),len(SEEDS),len(ARMS),2,d["eval"].sum(),-1)
    assert z.shape[-1]==d.y.nunique() and np.isfinite(z).all()
    np.savez_compressed(dest/"predictions.npz",logits=z,epochs=pick.to_numpy(),arms=ARMS,
                        endpoints=["selected",str(grid[-1])],seeds=SEEDS)
    print(ds,arch,"saved",z.shape,flush=True)


if __name__=="__main__":
    for name in sys.argv[1:] or ["UTD","MOT"]:
        assert name in ("UTD","MOT","UTD-long")
        ds = name.split("-")[0]
        long = name=="UTD-long"
        frame,tensors = prepare(ds,replay=long)
        for model in (["CNN","GRU"] if ds=="UTD" else ["GRU"]):
            fit(ds,model,frame,tensors,8,tuple(range(5,121,5)) if long else GRID)
