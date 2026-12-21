"""Post-hoc follow-up to the same-vs-shift comparison on the six-axis teacher."""
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
import pandas as pd
import torch

from train_views import OUT, FIRST, ce, pools, prepare, teacher_pool, teacher_features, student


def mixtures(original, augmented, labels, ix):
    sums = np.zeros_like(original, dtype=float)
    np.add.at(sums,ix,augmented)
    mean = sums/np.bincount(ix)[:,None]
    raw = original.astype(float)
    loc = np.arange(len(labels)), labels

    def combine(p, alt):
        q = alt.copy()
        q[loc] = 0
        q *= ((1-p[loc])/q.sum(1))[:,None]
        q[loc] = p[loc]
        return q.astype("float32")

    targets = dict(mean_p=combine(mean,raw), mean_r=combine(raw,mean), mean=mean.astype("float32"))
    for name,v in targets.items():
        assert v.min()>0
        np.testing.assert_allclose(v.sum(1),1,atol=3e-7,rtol=0)
        np.testing.assert_array_equal(v[loc],(original if name=="mean_r" else targets["mean"])[loc])
    return targets


def conditions(cross,orig,q,labels,ix,source):
    if not cross:
        for tag,v in mixtures(orig,q,labels,ix).items():
            yield tag,v[ix],2,.5,orig[ix]
        return
    def at_one(p):
        a = p.astype(float)**2
        return (a/a.sum(1,keepdims=True)).astype("float32")
    for t,weight in ((1,25),(1,50),(2,25)):
        base = q if t==2 else at_one(q)
        ref = orig if t==2 else at_one(orig)
        for v,label in [(base,"same"),(base[source],"shift")]:
            yield f"J{t}_{weight}_{label}",v,t,weight/100,ref[ix]


def fit(job):
    h, seeds, steps, cross = job
    name = "joint" if cross else "means"
    acc, labels, person, folds, data, _ = ce.train.tensors
    use = folds!=h
    x, y, u = acc[use],labels[use],person[use]
    gyro = torch.from_numpy(data["gyro"][use])
    w = ce.weights(u,y.numpy(),6)
    models, original = teacher_pool(h,data["features"],folds,person,labels.numpy())
    orig = original[6]["E"]
    for seed in seeds:
        path = OUT/f"fold{h}_{seed}"
        ix, views, dyn, source = prepare(x,gyro,y.numpy(),w,folds[use],h,seed,steps,models)
        q = dyn[6]["E"]
        freq = (w/np.bincount(ix))[ix]
        saved = pd.read_csv(path/"fit.csv").set_index("arm").loc["6_same_E"]
        np.testing.assert_allclose(np.average(abs(q.astype(float)-orig[ix]).sum(1)/2,weights=freq),
                                   saved.tv_raw,atol=1e-12,rtol=0)
        rows, scores = [], {}
        for tag,v,t,alpha,ref in conditions(cross,orig,q,y.numpy(),ix,source):
            net = student(h,seed,steps,x,y,w,ix,views,v,path,tag,t,alpha)
            with torch.no_grad():
                scores[tag] = net(acc[~use]).numpy()
                z = torch.cat([net(batch) for batch in x.split(1024)]).numpy()
            f1,nll = ce.train.by_person(z,y.numpy(),u)
            p = v.astype(float)
            stats = np.average(np.c_[p[np.arange(len(ix)),y.numpy()[ix]],-(p*np.log(p)).sum(1),
                                      p.argmax(1)==y.numpy()[ix],abs(p-ref).sum(1)/2],axis=0,weights=freq)
            rows.append((h,seed,tag,steps,len(ix),f1,nll,*stats))
        assert all(np.isfinite(z).all() for z in scores.values())
        np.savez_compressed(path/(name+".npz"),**scores)
        pd.DataFrame(rows,columns="fold seed arm steps presentations train_f1 train_nll p_true entropy top_correct tv_raw".split()
                     ).to_csv(path/(name+".csv"),index=False)
        print(name,h,seed,flush=True)


if __name__=="__main__":
    d, acc = pools.build("MOT",verify=True)
    ids, raw = pools.trials("MOT",d,with_gyro=True)
    pd.testing.assert_frame_equal(ids,d[ids.columns])
    np.testing.assert_array_equal(raw[:,:,:3],acc)
    d["eval"] = False
    data = dict(features=teacher_features(raw),gyro=raw[:,:,3:].transpose(0,2,1).copy())
    steps = pd.read_csv(FIRST/"stops.csv",index_col="fold").CE.to_dict()
    assert sys.argv[1:] in ([],["--cross"])
    jobs = [(h,ce.SEEDS[j:j+3],steps[h],"--cross" in sys.argv) for h in (1,0,2,3) for j in (0,3)]
    with ProcessPoolExecutor(8,initializer=ce.init_workers,initargs=ce.worker_args(d,acc,data)) as pool:
        list(pool.map(fit,jobs))
