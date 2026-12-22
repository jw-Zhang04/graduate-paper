"""Endpoint and path diagnostics added after the WISDM direction results. No training."""
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
from measure import ARMS, STEPS, PRED, derivative
from fit_direction import prepare, dataset, ce, Student, logits, JOBS, PATHS, TIMES, DEST
from scipy.special import log_softmax
import numpy as np
import pandas as pd
import torch


def account(base, changed, y, w):
    log0,log1 = log_softmax(base,axis=1),log_softmax(changed,axis=1)
    i = np.arange(len(y)),y
    diff = changed-base
    linear = (np.exp(log0)*diff).sum(1)-diff[i]
    remainder = (np.exp(log0)*(log0-log1)).sum(1)
    ce = log0[i]-log1[i]
    np.testing.assert_allclose(linear+remainder,ce,rtol=0,atol=2e-12)
    assert remainder.min()>-2e-12
    return [w@v for v in (linear,remainder,ce)]


def run(job):
    h,s = job
    name = f"fold{h}_{s}"
    record = torch.load(PATHS/(name+".pt"),map_location="cpu",weights_only=True)
    x,y,u,w,q,_,ty,tu = dataset(h)
    wt = ce.weights(u,y.numpy(),5)
    we = ce.weights(tu,ty,5)
    net = Student("motion",5)
    b = (q["Plus2"]-q["Minus2"])/2
    rows, grads = [], []
    with np.load(PRED/(name+".npz")) as saved:
        for t in TIMES:
            for a in (*ARMS,*STEPS) if t==600 else ARMS:
                net.load_state_dict(record[a][t])
                z = logits(net,x).astype(float)
                if t in (50,100,300,600) and a in ARMS:
                    hard,v,_ = derivative(net,x,y,w/w.sum(),b,q["U2"]-q["G2"])
                    grads.append((h,s,t,a,(hard@v).item(),((hard@v)/(hard.norm()*v.norm())).item()))
                if a in ARMS:
                    test = saved[f"{a}_{t}"].astype(float)
                if a=="G2":
                    base, held = z,test
                    continue
                rows.append((h,s,t,a,"train",*account(base,z,y.numpy(),wt/wt.sum())))
                if a in ARMS:
                    rows.append((h,s,t,a,"test",*account(held,test,ty,we/we.sum())))
    return rows,grads


if __name__=="__main__":
    start = monotonic()
    args,_ = prepare()
    scores,grads = [],[]
    with ProcessPoolExecutor(6,initializer=ce.init_workers,initargs=args) as proc:
        for j,(tables,local) in enumerate(proc.map(run,JOBS),1):
            scores.extend(tables)
            grads.extend(local)
            if j%4==0:
                print(j,"/ 24 sets", round(monotonic()-start),"s",flush=True)
    table = pd.DataFrame(scores,columns="h seed step arm side linear remainder ce_change".split())
    people = pd.read_csv(DEST/"people.csv.gz")
    keys = ["h","seed","step","side"]
    check = people.groupby(keys+["arm"]).CE.mean().unstack()
    expected = check.sub(check.G2,axis=0).stack()
    idx = table.set_index(keys+["arm"])
    np.testing.assert_allclose(idx.ce_change,expected.loc[idx.index],rtol=0,atol=2e-10)
    table.to_csv(DEST/"loss_path.csv",index=False)
    align = pd.DataFrame(grads,columns="h seed step arm dot cosine".split())
    earlier = pd.read_csv(DEST/"local.csv").query("from_step==600 and direction=='scaled'")
    np.testing.assert_allclose(align.query("step==600 and arm=='G2'").cosine,earlier.ce_cos,atol=1e-12)
    align.to_csv(DEST/"state_gradients.csv",index=False)
    print(table.query("step in (50,100,300,600)").groupby(["side","step","arm"])[
        ["linear","remainder","ce_change"]].mean().round(7))
    print(align.groupby(["step","arm"]).cosine.agg(["mean",lambda a:(a<0).sum()]))
