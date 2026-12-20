"""2x2 intervention on the training windows receiving the full teacher distribution."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run import OUT as FIRST, ce, pools

OUT = HERE/"results"


def fit(job):
    h,s,a,t = job
    soft = ce.train.tensors[4][a+str(h)]
    _,pred = ce.job(("MOT",(h,),s,"dense",t,t),soft=soft,save_dir=OUT/a)
    return pred[t]


def run():
    d,x = pools.build("MOT",verify=True)
    d["eval"] = False
    steps = pd.read_csv(FIRST/"stops.csv",index_col="fold").CE.to_dict()
    masks = dict(dense=np.ones(len(d),bool),score=d.score.to_numpy())
    for arm in ("S","M"):
        (OUT/arm).mkdir(exist_ok=True,parents=True)
    with np.load(FIRST/"targets.npz") as targets:
        for h in steps:
            y = d.loc[d.fold!=h,"y"].to_numpy()
            base,full = targets[f"H{h}"],targets[f"E{h}"]
            for arm,take in [("S",y>=4),("M",y<4)]:
                v = base.copy()
                v[take] = full[take]
                i = np.arange(len(y)),y
                np.testing.assert_array_equal(v[i],full[i])
                masks[arm+str(h)] = v
    jobs = [(h,s,a,t) for h,t in steps.items() for s in ce.SEEDS for a in ("S","M")]
    args = ce.worker_args(d,x,masks)
    logits = {}
    with ProcessPoolExecutor(8,initializer=ce.init_workers,initargs=args) as workers:
        for (h,s,a,_),z in zip(jobs,workers.map(fit,jobs),strict=True):
            assert z.shape==((d.score & (d.fold==h)).sum(),6) and np.isfinite(z).all()
            logits[f"{h}_{s}_{a}"] = z
            if len(logits)%12==0:
                print("paired training",len(logits),len(jobs),flush=True)
    np.savez_compressed(OUT/"logits.npz",**logits)


if __name__=="__main__":
    run()
