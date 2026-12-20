"""Post-hoc REALDISP diagnostic. Swap only the roster at each existing four-fold checkpoint."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from pools import OUT, build
from retrain import SEEDS, init_workers, job, pools, train, worker_args


def replay(task):
    old, h, s, stop = task
    x,y,person,fold,masks,test = train.tensors
    # Keep the four-fold tag for an identical random stream. Evaluate only the requested step.
    held = masks["old"]==old if old>=0 else fold==h
    train.tensors = x,y,person,np.where(held,h,-1),masks,test
    _,z = job(("REALDISP",(h,),s,"dense",0,stop))
    train.tensors = x,y,person,fold,masks,test
    return z[stop]


def main():
    path = OUT/"REALDISP"
    d,x = build("REALDISP",verify=True)
    args = worker_args(d.assign(**{"eval":False}),x,
                       {**pools(d),"score":d.score.to_numpy(),"old":d.old_fold.to_numpy()})
    picks = pd.read_csv(path/"selection.csv").query("pool=='dense' and h>=0").set_index("h").step
    shared = d[["old_fold","fold"]].drop_duplicates().sort_values(["old_fold","fold"])
    tasks = [(a,b,s,int(picks[b])) for a,b in shared.itertuples(index=False,name=None) for s in SEEDS]
    rows = []
    with ProcessPoolExecutor(8,initializer=init_workers,initargs=args) as pool, np.load(path/"logits.npz") as ref:
        first = (-1,0,SEEDS[0],int(picks[0]))
        z0 = pool.submit(replay,first)
        jobs = pool.map(replay,tasks)
        np.testing.assert_array_equal(z0.result(), ref[f"0_{SEEDS[0]}_dense_{picks[0]}"])
        for i,((a,h,s,step),z) in enumerate(zip(tasks,jobs,strict=True),1):
            target = d.score & d.old_fold.eq(a)
            g = d[target].reset_index(drop=True)
            for u,t in g[g.fold==h].groupby("person"):
                assert not d.loc[d.person==u,"old_fold"].ne(a).any()
                assert not d.loc[d.person==u,"fold"].ne(h).any()
                f1,nll = train.by_person(z[t.index],t.y.to_numpy(),t.person.to_numpy())
                rows.append((a,h,u,s,step,f1,nll))
            if i%12==0:
                print(i,len(tasks),flush=True)
    out = pd.DataFrame(rows,columns="old_fold h person seed step f1_six nll_six".split())
    new = pd.read_csv(path/"scores.csv.gz").query("run=='dense'")
    out = out.merge(new,on=["person","h","seed"],validate="one_to_one")
    assert len(out)==17*len(SEEDS)
    out["delta"] = out.f1 - out.f1_six
    out.to_csv(path/"roster.csv",index=False)
    print(out[["f1_six","f1","nll_six","nll","delta"]].mean())
    print(out.groupby("h").delta.mean())
    print(out.groupby("seed").delta.mean())
    print("4 folds better",int(out.groupby("person").delta.mean().gt(0).sum()))


if __name__=="__main__":
    main()
