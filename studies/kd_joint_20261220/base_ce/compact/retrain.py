"""One fixed three-layer accelerometer CNN. Matched updates across data pools."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from time import monotonic
import sys

import numpy as np
import pandas as pd

from pools import OUT, SETS, build
from baseline import SEEDS, INNER, train, worker_args, init_workers

# Validation interval, cosine decay length, maximum updates. Each batch has 96 windows.
BUDGET = {"USC":(60,720,1080), "MOT":(50,600,900),
          "PAMAP2":(40,540,720), "REALDISP":(120,1080,2160)}


def pools(d):
    masks = {"indexed":d.old_row.ge(0).to_numpy(), "dense":np.ones(len(d),bool)}
    if not np.array_equal(masks["indexed"], d.restricted):
        masks["restricted"] = d.restricted.to_numpy()
    return masks


def batches(n, rng):
    left = np.empty(0,dtype=np.int64)
    while True:
        ids = np.concatenate([left,rng.permutation(n)])
        k = len(ids)//96*96
        yield from ids[:k].reshape(-1,96)
        left = ids[k:]


def weights(person, labels, k):
    # Each person-action contributes the same total weight despite different recording lengths.
    _, inv, count = np.unique(person*k+labels,return_inverse=True,return_counts=True)
    return 1/count[inv]


def job(args, *, soft=None, save_dir=None, label_smoothing=0.):
    import torch
    from model import Student, augment
    ds, held, seed, pool, stop, anchor = args
    interval, decay, cap = BUDGET[ds]
    acc, y, person, fold, masks, _ = train.tensors
    use = masks[pool] & ~np.isin(fold,held)
    x, labels = acc[use], y[use]
    k = int(y.max())+1
    assert labels.unique().numel()==k and not np.intersect1d(person[use],person[np.isin(fold,held)]).size
    w = torch.from_numpy(weights(person[use],labels.numpy(),k).astype("float32"))
    if soft is not None:
        assert not label_smoothing
        assert soft.shape == (len(x),k) and save_dir is not None
        target = torch.from_numpy(soft.astype("float32"))
    tag = 99 if not held else held[0] if len(held)==1 else 10+10*held[0]+held[1]
    torch.manual_seed(101*seed+tag)
    order = batches(len(x),np.random.default_rng([239,seed,tag]))
    net = Student("motion",k)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,decay,eta_min=.0003)
    val = {v:(fold==v)&masks["score"] for v in held}
    rows, outputs = [], {}
    inner = len(held)==2
    for step in range(1,(cap if inner else max(stop,anchor))+1):
        net.train()
        ix = torch.from_numpy(next(order))
        opt.zero_grad(set_to_none=True)
        logits = net(augment(x[ix]))
        loss = torch.nn.functional.cross_entropy(logits,labels[ix],reduction="none",
                                                 label_smoothing=label_smoothing)
        if soft is not None:
            # T=2, equal CE/KD mixture. The teacher entropy is constant in the student.
            loss = .5*loss - 2*(target[ix]*torch.log_softmax(logits/2,1)).sum(1)
        ((loss*w[ix]).sum()/w[ix].sum()).backward()
        opt.step()
        if step<=decay:
            schedule.step()
        if step%interval or (not inner and step not in (stop,anchor)):
            continue
        net.eval()
        with torch.no_grad():
            if inner:
                for h,v in (held,held[::-1]):
                    m = val[v]
                    score = train.by_person(net(acc[m]).numpy(),y[m].numpy(),person[m])
                    rows.append((h,v,seed,pool,step,*score))
                continue
            if step==stop or (save_dir is not None and step==anchor):
                assert 96*step>=len(x)
                fname = f"fold{held[0]}_{seed}.pt" if held else "full.pt"
                path = OUT/ds/pool/fname if save_dir is None else save_dir/f"{step}_{fname}"
                torch.save(dict(ds=ds,arm="motion",pool=pool,seed=seed,classes=k,step=step,
                                n=len(x),people=np.unique(person[use]).tolist(),held=list(held),
                                state=net.state_dict()), path)
                if held:
                    z = torch.cat([net(batch) for batch in x.split(1024)]).numpy()
                    rows.append((held[0],seed,pool,step,len(x),*train.by_person(z,labels.numpy(),person[use])))
            if held:
                outputs[step] = net(acc[val[held[0]]]).numpy()
    return rows,outputs


def select(val,d):
    size = d.groupby("fold").person.nunique()
    both = pd.concat([val,val.assign(h=-1)],ignore_index=True)
    w = both.v.map(size)
    keys = [both.h,both.pool,both.step]
    curve = (both[["val_f1","val_nll"]].mul(w,axis=0).groupby(keys).sum()
             .div(w.groupby(keys).sum(),axis=0)).reset_index()
    # A deployable checkpoint has covered even the largest pool at least once.
    feasible = curve[curve.step*96>=len(d)]
    best = feasible.sort_values(["val_nll","step"]).drop_duplicates(["h","pool"])
    pick = (best[best.pool!="restricted"].sort_values(["val_f1","val_nll","pool"],ascending=[False,True,True])
            .drop_duplicates("h").set_index("h").pool)
    best = best.assign(chosen=best.pool.eq(best.h.map(pick))).sort_values(["h","pool"])
    return curve,best


def run(ds):
    start = monotonic()
    print(ds,"preparing",flush=True)
    d,raw = build(ds)
    dest = OUT/ds
    masks = pools(d)
    folds = sorted(d.fold.astype(int).unique().tolist())
    seeds = SEEDS[:3] if ds=="PAMAP2" else SEEDS
    for name in masks:
        (dest/name).mkdir(exist_ok=True)
    args = worker_args(d.assign(**{"eval":False}),raw,{**masks,"score":d.score.to_numpy()})
    with ProcessPoolExecutor(8, initializer=init_workers,initargs=args) as workers:
        jobs = [(ds,p,s,a,None,None) for p in combinations(folds,2) for s in INNER for a in masks]
        rows = []
        for i,(r,_) in enumerate(workers.map(job,jobs),1):
            rows.extend(r)
            if i%12==0 or i==len(jobs):
                print(ds,"inner",i,len(jobs),round(monotonic()-start),flush=True)
        val = pd.DataFrame(rows,columns="h v seed pool step val_f1 val_nll".split())
        interval,_,cap = BUDGET[ds]
        assert len(val)==2*len(jobs)*(cap//interval) and not val.duplicated(list(val.columns[:5])).any()
        assert val.h.ne(val.v).all() and np.isfinite(val[["val_f1","val_nll"]]).all().all()
        val.to_csv(dest/"inner.csv.gz",index=False)
        curve,best = select(val,d)
        curve.to_csv(dest/"curves.csv",index=False)
        best.to_csv(dest/"selection.csv",index=False)
        stops = best.pivot(index="h",columns="pool",values="step")
        print(ds,"steps",stops.to_dict("index"),flush=True)
        jobs = [(ds,(h,),s,a,int(stops.at[h,a]),int(stops.at[h,"indexed"]))
                for h in folds for s in seeds for a in masks]
        jobs += [(ds,(),SEEDS[0],a,int(stops.at[-1,a]),0) for a in ("indexed","dense")]
        fits,logits = [],{}
        for i,(p,(r,z)) in enumerate(zip(jobs,workers.map(job,jobs),strict=True),1):
            fits.extend(r)
            for step,a in z.items():
                assert np.isfinite(a).all()
                logits[f"{p[1][0]}_{p[2]}_{p[3]}_{step}"]=a
            if i%12==0 or i==len(jobs):
                print(ds,"refit",i,len(jobs),round(monotonic()-start),flush=True)
        pd.DataFrame(fits,columns="h seed pool step windows train_f1 train_nll".split()).to_csv(dest/"fit.csv",index=False)
        np.savez_compressed(dest/"logits.npz",**logits)
    print(ds,"done",round(monotonic()-start),flush=True)


if __name__=="__main__":
    for name in sys.argv[1:] or SETS:
        run(name)
