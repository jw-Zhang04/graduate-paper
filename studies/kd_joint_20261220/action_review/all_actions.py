"""Separate all-action acceleration-only fits. No teacher or model selection."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"selection"))
from cohorts import OUT, KU_FILE, ce, ku_stream, pools, wisdm, wisdm_accel
from model import Student, augment
from run_selection import logits

DEST = HERE/"results"
NAMES = {
    "MOT":"down up walk jog stand sit".split(),
    "KU":"stand sit talk_sit talk_stand stand_sit lie lie_stand pick jump pushup situp walk backward circle run up down pingpong".split(),
    "WISDM":"walk jog stairs sit stand typing teeth soup chips pasta drinking sandwich kicking catch dribbling writing clapping folding".split(),
}
CODES = "ABCDEFGHIJKLMOPQRS"
NAMES["Wrist"] = NAMES["WISDM"]


def streams(ds):
    if ds=="KU":
        with ZipFile(KU_FILE) as z:
            for name in sorted(z.namelist()):
                if not name.endswith(".csv"):
                    continue
                _,folder,file = name.split("/")
                x = pd.read_csv(z.open(name),header=None,usecols=range(4)).to_numpy()
                yield int(file.split("_")[0]),int(folder.split(".")[0]),file,x
    else:
        device = "watch" if ds=="Wrist" else "phone"
        with ZipFile(wisdm_accel.SOURCE) as z:
            for p in range(1600,1651):
                text = z.read(f"wisdm-dataset/raw/{device}/accel/data_{p}_accel_{device}.txt")
                d = pd.read_csv(BytesIO(text.replace(b";",b"")),names=["person","act","t","x","y","z"])
                assert d.person.eq(p).all()
                for a,part in d.groupby("act"):
                    x = part[["t","x","y","z"]].drop_duplicates()
                    assert x.t.is_monotonic_increasing and x.t.is_unique
                    yield p,CODES.index(a),a,x


def build(ds):
    if ds=="MOT":
        old = pd.read_csv(OUT/ds/"train.csv.gz")
        d,x = pools.trials(ds,old)
        pd.testing.assert_frame_equal(d,old[d.columns])
        assert d.groupby("person").trial.nunique().eq(15).all()
        return old[["person","y","trial","start","fold"]],x
    audit, rows, windows = [],[],[]
    for p,label,file,raw in streams(ds):
        if ds=="KU":
            rollback = max(0.,-np.diff(raw[:,0]).min())
            if rollback>1:
                audit.append((p,label,file,rollback,0,0,0,0))
                continue
            assert np.isfinite(raw).all()
            if .008 <= np.median(np.diff(raw[:,0]).round(6)) <= .012:
                t,xyz = ku_stream(raw)
            else:
                # The extra recordings include batched timestamps. Average same-time values,
                # then apply the same within-window sampling and gap rules as for other users.
                frame = pd.DataFrame(raw[:,1:],index=np.rint(raw[:,0]*wisdm.SEC).astype("int64"))
                frame = frame.groupby(level=0).mean()
                t,xyz = frame.index.to_numpy(),frame.to_numpy()
        else:
            rollback = 0
            t,xyz = raw.t.to_numpy(),raw[["x","y","z"]].to_numpy()
        count = (t[-1]-t[0])//(2*wisdm.SEC)
        kept = 0
        for i in range(count):
            start = t[0]+i*2*wisdm.SEC
            window = wisdm.signal(t,xyz,start)
            if window is None or not np.any(window):
                continue
            rows.append((p,label,file,i,start))
            windows.append(window)
            kept += 1
        audit.append((p,label,file,rollback,t[0],t[-1],count,kept))
    records = pd.DataFrame(audit,columns="person y file rollback_s first_ns last_ns possible valid".split())
    records.to_csv(DEST/f"{ds}_recordings.csv",index=False)
    d = pd.DataFrame(rows,columns="person y file window start_ns".split())
    base = "WISDM" if ds=="Wrist" else ds
    old = pd.read_csv(OUT/base/"evaluation.csv.gz").groupby("person").fold.first().to_dict()
    new = sorted(set(d.person)-set(old))
    for p in np.random.default_rng(20261222).permutation(new):
        old[p] = int(np.bincount(list(old.values()),minlength=4).argmin())
    d["fold"] = d.person.map(old)
    print(ds,len(d),len(records),d.person.nunique(),records.valid.eq(0).sum(),"empty",flush=True)
    return d,np.stack(windows).astype("float32")


def fit(job, *, train_scores=None):
    ds,h,seed = job
    raw, labels, people, folds, _, _ = ce.train.tensors
    held = folds==h
    x,y,u = raw[~held],labels[~held],people[~held]
    k = len(NAMES[ds])
    assert len(y.unique())==k and not set(u).intersection(people[held])
    # Class then subject balanced, even when some people did not perform every activity.
    ids = y.numpy()
    w = ce.weights(u,ids,k)
    w /= np.bincount(ids,weights=w)[ids]
    np.testing.assert_allclose(np.bincount(ids,weights=w),1)
    w = torch.from_numpy(w.astype("float32"))
    steps = max(600,int(np.ceil(6*len(y)/96)))
    torch.manual_seed(101*seed+h)
    stream = ce.batches(len(y),np.random.default_rng([239,seed,h]))
    net = Student("motion",k)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0003)
    scores = []
    for step in range(1,steps+1):
        b = torch.from_numpy(next(stream))
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(net(augment(x[b])),y[b],reduction="none")
        ((loss*w[b]).sum()/w[b].sum()).backward()
        opt.step()
        lr.step()
        if step in (steps//2,steps):
            z = logits(net,raw[held])
            assert np.isfinite(z).all()
            scores.append(z.argmax(1).astype("uint8"))
            if train_scores is not None:
                train_scores.append(logits(net,x).argmax(1))
    return h,seed,steps,scores


def clean(ds):
    DEST.mkdir(exist_ok=True)
    d,x = build(ds)
    assert np.isfinite(x).all() and not d.duplicated().any()
    assert d.groupby("person").fold.nunique().eq(1).all()
    assert set(d.y)==set(range(len(NAMES[ds]))) and len(d)==len(x)
    # Detect identical full windows attributed to different users.
    _,groups = np.unique(x.reshape(len(x),-1),axis=0,return_inverse=True)
    if len(np.unique(groups))<len(d):
        dup = d[pd.Series(groups).duplicated(keep=False)].copy()
        dup["group"] = groups[dup.index]
        if ds=="MOT":
            # Preserve the original 15-trial pool. Trials 5 and 13 repeat within one person.
            assert len(dup)==204 and dup.person.eq(1).all() and dup.y.eq(5).all()
            assert set(dup.trial)=={5,13} and dup.groupby("group").trial.nunique().eq(2).all()
            assert dup.groupby("group").start.nunique().eq(1).all()
            return d,x
        dup.to_csv(DEST/f"{ds}_duplicates.csv",index=False)
        # Discard ambiguous duplicates, keep one copy for repeats of the same person/action.
        safe = d.groupby(groups)[["person","y"]].transform("nunique").eq(1).all(axis=1)
        keep = safe & ~pd.Series(groups).duplicated()
        print(ds,"removed",sum(~keep),"repeated or ambiguous windows",flush=True)
        d,x = d[keep].reset_index(drop=True),x[keep]
    return d,x


def run(ds):
    d,x = clean(ds)
    inputs = ce.worker_args(d.assign(**{"eval":False}),x,{})
    out = d.copy()
    jobs = [(ds,h,seed) for h in range(4) for seed in ce.SEEDS]
    with ProcessPoolExecutor(6,initializer=ce.init_workers,initargs=inputs) as pool:
        for h,seed,steps,(mid,last) in pool.map(fit,jobs):
            ix = out.fold==h
            out.loc[ix,"steps"] = steps
            out.loc[ix,"mid_"+str(seed)] = mid
            out.loc[ix,"ce_"+str(seed)] = last
            if seed==ce.SEEDS[-1]:
                print(ds,h,steps,len(last),flush=True)
    assert not out.isna().any().any()
    out[out.columns[len(d.columns):]] = out.iloc[:,len(d.columns):].astype(int)
    out.to_csv(DEST/f"{ds}_predictions.csv.gz",index=False)


if __name__=="__main__":
    for ds in sys.argv[1:] or NAMES:
        run(ds)
