"""Temperature by soft-target weight by target content, fixed six-axis raw teacher."""
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import numpy as np
import pandas as pd
import torch

from train_views import FIRST, OUT, ce, pools, supervision, student


def fit(job):
    start = monotonic()
    h, seed, steps = job
    acc, labels, people, folds, _, _ = ce.train.tensors
    use = folds!=h
    x, y, u = acc[use], labels[use], people[use]
    w = ce.weights(u,y.numpy(),6)
    rng = np.random.default_rng([239,seed,h])
    batches = ce.batches(len(x),rng)
    ix = np.concatenate([next(batches) for _ in range(steps)])
    path = OUT/f"fold{h}_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    with np.load(FIRST/"targets.npz") as archive:
        orig = {arm:archive[f"{arm}{h}"] for arm in "DHE"}
    q = orig["E"].astype(float)**2
    q /= q.sum(1,keepdims=True)
    yy = y.numpy()
    t1 = supervision(q,yy,w)
    t1["D"] = np.stack([np.average(q[yy==c],weights=w[yy==c],axis=0)
                        for c in range(6)])[yy].astype("float32")
    np.testing.assert_array_equal(t1["E"].argmax(1),orig["E"].argmax(1))
    rows, scores = [], {}
    for temp, alpha, targets in ((2,.5,orig),(2,.25,orig),(1,.5,t1),(1,.25,t1)):
        for arm, v in targets.items():
            tag = f"T{temp}_{int(100*alpha)}_{arm}"
            if temp==2 and alpha==.5:
                if arm!="D" or seed!=ce.SEEDS[0]:
                    continue
                tag = "6_raw_D"
            net = student(h,seed,steps,x,y,w,ix,None,v[ix],path,tag,temp,alpha)
            if tag=="6_raw_D":
                continue
            with torch.no_grad():
                scores[tag] = net(acc[~use]).numpy()
                z = torch.cat([net(batch) for batch in x.split(1024)]).numpy()
            f1,nll = ce.train.by_person(z,yy,u)
            p = v[ix].astype(float)
            stats = np.average(np.c_[p[np.arange(len(ix)),yy[ix]],-(p*np.log(p)).sum(1),
                                      p.argmax(1)==yy[ix]],axis=0,weights=(w/np.bincount(ix))[ix])
            rows.append((h,seed,tag,steps,len(ix),f1,nll,*stats))
    assert len(scores)==9 and all(np.isfinite(z).all() for z in scores.values())
    np.savez_compressed(path/"loss.npz",**scores)
    pd.DataFrame(rows,columns="fold seed arm steps presentations train_f1 train_nll p_true entropy top_correct".split()
                 ).to_csv(path/"loss.csv",index=False)
    print("loss",h,seed,round(monotonic()-start),"s",flush=True)


def main():
    d, raw = pools.build("MOT",verify=True)
    d["eval"] = False
    steps = pd.read_csv(FIRST/"stops.csv",index_col="fold").CE.to_dict()
    jobs = [(h,s,steps[h]) for h in (1,0,2,3) for s in ce.SEEDS]
    with ProcessPoolExecutor(8,initializer=ce.init_workers,initargs=ce.worker_args(d,raw,{})) as pool:
        list(pool.map(fit,jobs))


if __name__=="__main__":
    main()
