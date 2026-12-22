"""Paired replay on the original splits. Audit only; never select on outer results."""
from pathlib import Path
import sys
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"selection"))
from run_selection import (FOLDS, SEEDS, OUT, ce, inputs, steps, teacher_dir, verify_ledger,
                           supervision, Student, replay_inputs, loss, scores, logits)

DEST = HERE/"results"
COMMON = ("CE","E2","PG2")
EXTRA = ("CE0","CE30","T1a50","T2a25")
KEY = ["h","v","person","seed","arm","step"]


def objective(arm,z,i,y,w,q):
    if arm in ("T1a50","T2a25"):
        t,alpha = (1,.50) if arm=="T1a50" else (2,.25)
        hard = F.cross_entropy(z,y[i],reduction="none")
        soft = -(q["E"+str(t)][i]*F.log_softmax(z/t,1)).sum(1)
        return (w[i]*((1-alpha)*hard+alpha*t*t*soft)).sum()/w[i].sum()
    return loss("CE" if arm.startswith("CE") else arm,z,i,y,w,q)[0]


def fit(job):
    ds,held,seed,arm = job
    inner = len(held)==2
    raw,labels,people,fold,meta,test = ce.train.tensors
    ty,tu,tf = meta["eval"]
    mask = ~np.isin(fold,held)
    x,y,u = raw[mask],labels[mask],people[mask]
    k = int(y.max())+1
    assert set(u).isdisjoint(tu[np.isin(tf,held)])
    q = {a:torch.from_numpy(t) for a,t in meta[held].items()}
    w = torch.from_numpy(ce.weights(u,y.numpy(),k).astype("float32"))
    tag = 10+10*held[0]+held[1] if inner else held[0]
    batches,views,states = replay_inputs(x,tag,seed,600,k)
    assert batches[:min(steps(ds,h) for h in held)].unique().numel()==len(y)
    torch.manual_seed(101*seed+tag)
    net = Student("motion",k)
    assert net.drop.p==.15
    net.drop.p = {"CE0":0.,"CE30":.30}.get(arm,.15)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.0003)
    times = {steps(ds,h) for h in held}
    times.update((150,300,450,600) if inner else (600,))
    rows = []
    for j,i in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        torch.set_rng_state(states[j])
        cost = objective(arm,net(views[j]),i,y,w,q)
        cost.backward()
        opt.step()
        lr.step()
        t = j+1
        if t not in times:
            continue
        assert torch.isfinite(cost)
        for h in held:
            v = sum(held)-h if inner else h
            use = tf==v
            z = logits(net,test[use])
            if not inner and t==steps(ds,h):
                with np.load(OUT/ds/f"fold{h}_{seed}/scores.npz") as f:
                    np.testing.assert_array_equal(z,f[arm])
            for p,n,f1,nll,acc in scores(z,ty[use],tu[use]):
                rows.append((h,v,p,seed,arm,t,"valid" if inner else "outer",n,f1,nll,acc))
        if arm in COMMON or arm.startswith("CE"):
            for p,n,f1,nll,acc in scores(logits(net,x),y.numpy(),u):
                rows.append((held[0],held[-1],p,seed,arm,t,"train",n,f1,nll,acc))
    return rows


def run(ds):
    d,x,_,test,a,_ = inputs(ds)
    verify_ledger(d,teacher_dir(ds))
    meta = {"eval": (test.y.to_numpy(),test.person.to_numpy(),test.fold.to_numpy())}
    inner = list(combinations(FOLDS,2))
    outer = [(h,) for h in FOLDS if ds=="MOT" and steps(ds,h)!=600]
    with np.load(teacher_dir(ds)/"targets.npz") as saved:
        for held in inner+outer:
            sub = d[~d.fold.isin(held)].reset_index(drop=True)
            targets = supervision(sub,saved,held)
            meta[held] = {a:targets[a] for a in ("E1","E2","PG2")}
    fit_args = ce.worker_args(d.assign(**{"eval":False}),x,meta)
    eval_x = ce.worker_args(test.assign(**{"eval":False}),a,{})[0]
    jobs = [(ds,h,z,arm) for h in inner for z in SEEDS[:2] for arm in COMMON+EXTRA]
    jobs += [(ds,h,z,arm) for h in outer for z in ce.SEEDS for arm in COMMON]
    print(ds,len(jobs),"fits",flush=True)
    rows = []
    with ProcessPoolExecutor(8,initializer=ce.init_workers,initargs=(*fit_args[:-1],eval_x)) as proc:
        for j,batch in enumerate(proc.map(fit,jobs),1):
            rows.extend(batch)
            if j%28==0:
                print(ds,j,flush=True)
    result = pd.DataFrame(rows,columns=KEY+["split","n","F1","NLL","acc"])
    assert not result.duplicated(KEY+["split"]).any()
    assert np.isfinite(result[["F1","NLL","acc"]]).all().all()
    check = result[(result.split=="valid")&result.arm.isin(COMMON)].set_index(KEY)
    old = pd.read_csv(OUT/ds/"inner.csv.gz")
    old = old[old.arm.isin(COMMON)&old.seed.isin(SEEDS[:2])].set_index(KEY)
    fields = ["n","F1","NLL","acc"]
    np.testing.assert_allclose(check.loc[old.index,fields],old[fields],rtol=0,atol=1e-9)
    result.to_csv(DEST/f"{ds}_paths.csv.gz",index=False)
    print(ds,"matched",len(old),"inner scores and",len(outer)*len(ce.SEEDS)*len(COMMON),"outer arrays",flush=True)


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    for ds in sys.argv[1:] or ["KU","WISDM","MOT"]:
        run(ds)
