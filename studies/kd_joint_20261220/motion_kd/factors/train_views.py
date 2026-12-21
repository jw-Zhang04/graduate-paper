"""Matched teachers, input views, and supervision on the original MotionSense splits."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
sys.path.insert(0, str(HERE.parent))
from run import OUT as FIRST, ce, pools, teacher_features
from model import Student, augment
from train import ExtraTreesClassifier

VIEWS = ("raw", "same", "shift")
AXES = (3, 6)


def supervision(q, labels, weights):
    k = q.shape[1]
    avg = np.stack([np.average(q[labels==j], weights=weights[labels==j], axis=0) for j in range(k)])
    shared = avg[labels]
    ix = np.arange(len(q)), labels
    p = q[ix]
    h = shared*((1-p)/(1-shared[ix]))[:,None]
    h[ix] = p
    e, h = q.astype("float32"), h.astype("float32")
    np.testing.assert_array_equal(e[ix], h[ix])
    for j in range(k):
        keep = labels==j
        np.testing.assert_allclose(np.average((e-h)[keep].astype(float),weights=weights[keep],axis=0),
                                   0, atol=1e-7, rtol=0)
    for v in (e,h):
        assert v.min()>0
        np.testing.assert_allclose(v.sum(1),1.,rtol=0,atol=3e-7)
    return {"E":e, "H":h}


def teacher_pool(h, features, fold, person, y, *, source=FIRST, axes_list=AXES):
    train = fold!=h
    k = int(y.max())+1
    models, targets = {}, {}
    for axes in axes_list:
        x = features[:,:32] if axes==3 else features
        raw = np.full((len(y),k),np.nan,dtype="float32")
        for j in sorted(set(fold[train])):
            fit = train & (fold!=j)
            assert len(np.unique(person[fit]))*2==len(np.unique(person)) and set(person[fit]).isdisjoint(person[~fit])
            teacher = ExtraTreesClassifier(n_estimators=128,min_samples_leaf=5,criterion="entropy",
                                           max_features="sqrt",class_weight="balanced",random_state=7201)
            teacher.fit(x[fit],y[fit])
            models[axes,j] = teacher
            raw[fold==j] = teacher.predict_proba(x[fold==j])
        assert np.isnan(raw[~train]).all()
        q = ce.train.soften(raw[train])
        targets[axes] = supervision(q, y[train], ce.weights(person[train], y[train], k))
    with np.load(source/"targets.npz") as saved:
        for arm in ("H","E"):
            np.testing.assert_array_equal(saved[f"{arm}{h}"], targets[6][arm])
    return models, targets


def prepare(x, gyro, labels, weights, fold, h, seed, steps, models):
    torch.manual_seed(101*seed+h)
    k = int(labels.max())+1
    net = Student("motion",k)
    order = ce.batches(len(x),np.random.default_rng([239,seed,h]))
    batches = np.stack([next(order) for _ in range(steps)])
    indices = batches.ravel()
    count = np.bincount(indices,minlength=len(x))
    assert count.min() >= 2
    views = torch.empty((steps,96,3,100))
    features = np.empty((len(indices),64),dtype="float32")
    buffer = []
    for i,batch in enumerate(batches):
        state = torch.get_rng_state()
        views[i] = augment(x[batch])
        torch.set_rng_state(state)
        gy = augment(gyro[batch])
        net.drop(torch.ones((96,net.head.in_features)))
        buffer.append(torch.cat((views[i],gy),dim=1).transpose(1,2))
        if len(buffer)==32 or i==steps-1:
            features[96*(i+1-len(buffer)):96*(i+1)] = teacher_features(torch.cat(buffer).contiguous().numpy())
            buffer.clear()
    # Derange presentation order separately for each underlying training window.
    order = np.argsort(indices,kind="stable")
    ends = count.cumsum()-1
    source = np.empty_like(order)
    source[order] = np.roll(order,-1)
    source[order[ends]] = order[ends-count+1]
    np.testing.assert_array_equal(np.sort(source),np.arange(len(indices)))
    assert np.all(source!=np.arange(len(indices))) and np.array_equal(indices[source],indices)
    dynamic = {}
    for axes in sorted({a for a,_ in models}):
        z = np.empty((len(indices),k),dtype="float32")
        for j in np.unique(fold):
            ix = fold[indices]==j
            z[ix] = models[axes,j].predict_proba(features[ix, :32 if axes==3 else 64])
        dynamic[axes] = supervision(ce.train.soften(z), labels[indices], (weights/count)[indices])
    return indices, views, dynamic, source


def student(h, seed, step, x, labels, weights, ix, views, target, save, tag, temp=2., alpha=.5):
    torch.manual_seed(101*seed+h)
    net = Student("motion",6)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,ce.BUDGET["MOT"][1],eta_min=.0003)
    soft = torch.from_numpy(target).reshape(step,96,6)
    w = torch.from_numpy(weights.astype("float32"))
    for i,batch in enumerate(torch.from_numpy(ix).reshape(step,96)):
        opt.zero_grad(set_to_none=True)
        transformed = augment(x[batch])
        if views is not None:
            assert torch.equal(transformed,views[i])
        logits = net(transformed)
        hard = torch.nn.functional.cross_entropy(logits,labels[batch],reduction="none")
        loss = (1-alpha)*hard-alpha*temp**2*(soft[i]*torch.log_softmax(logits/temp,1)).sum(1)
        ((loss*w[batch]).sum()/w[batch].sum()).backward()
        opt.step()
        schedule.step()
    if tag.startswith("6_raw"):
        old = torch.load(FIRST/tag[-1]/f"{step}_fold{h}_{seed}.pt",weights_only=True,map_location="cpu")
        assert all(torch.equal(t,old["state"][k]) for k,t in net.state_dict().items())
    else:
        torch.save(dict(ds="MOT",arm="motion",pool="dense",seed=seed,classes=6,step=step,n=len(x),
                        people=sorted(set(map(int,ce.train.tensors[2][ce.train.tensors[3]!=h]))),
                        held=[h],condition=tag,state=net.state_dict()),save/f"{tag}.pt")
    return net.eval()

def fit(job):
    h, seeds, steps = job
    acc, labels, person, folds, data, _ = ce.train.tensors
    use = folds!=h
    x, y, u = acc[use], labels[use], person[use]
    gy = torch.from_numpy(data["gyro"][use])
    tr = y.numpy()
    w = ce.weights(u,tr,6)
    models, original = teacher_pool(h,data["features"],folds,person,labels.numpy())
    for seed in seeds:
        start = monotonic()
        path = OUT/f"fold{h}_{seed}"
        path.mkdir(exist_ok=True)
        ix, views, dynamic, source = prepare(x,gy,tr,w,folds[use],h,seed,steps,models)
        scores, rows = {}, []
        for axes in (6,3):
            for view in VIEWS:
                for arm in ("E","H"):
                    tag = f"{axes}_{view}_{arm}"
                    if view=="raw":
                        q = original[axes][arm][ix]
                    else:
                        q = dynamic[axes][arm]
                        if view=="shift":
                            q = q[source]
                    net = student(h,seed,steps,x,y,w,ix,views,q,path,tag)
                    with torch.no_grad():
                        scores[tag] = net(acc[~use]).numpy()
                        z = torch.cat([net(batch) for batch in x.split(1024)]).numpy()
                    f1,nll = ce.train.by_person(z,tr,u)
                    v = q.astype(float)
                    mass = v[np.arange(len(ix)),tr[ix]]
                    freq = (w/np.bincount(ix))[ix]
                    stats = np.average(np.c_[mass, -(v*np.log(v)).sum(1),v.argmax(1)==tr[ix],
                                               np.abs(v-original[axes][arm][ix]).sum(1)/2],
                                       axis=0, weights=freq)
                    rows.append((h,seed,tag,steps,len(ix),f1,nll,*stats))
        assert len(scores)==12 and all(np.isfinite(z).all() for z in scores.values())
        np.savez_compressed(path/"predictions.npz",**scores)
        pd.DataFrame(rows,columns="fold seed arm steps presentations train_f1 train_nll p_true entropy top_correct tv_raw".split()
                     ).to_csv(path/"fit.csv",index=False)
        print("verified 2 anchors + 10 fits",h,seed,round(monotonic()-start),"s",flush=True)


def main():
    d, acc = pools.build("MOT",verify=True)
    ids, raw = pools.trials("MOT",d,with_gyro=True)
    pd.testing.assert_frame_equal(ids,d[ids.columns])
    np.testing.assert_array_equal(raw[:,:,:3],acc)
    d["eval"] = False
    data = dict(features=teacher_features(raw),gyro=raw[:,:,3:].transpose(0,2,1).copy())
    steps = pd.read_csv(FIRST/"stops.csv",index_col="fold").CE.to_dict()
    assert steps=={0:400,1:600,2:350,3:300}
    OUT.mkdir(parents=True,exist_ok=True)
    jobs = [(h,ce.SEEDS[j:j+3],steps[h]) for h in (1,0,2,3) for j in (0,3)]
    with ProcessPoolExecutor(8,initializer=ce.init_workers,initargs=ce.worker_args(d,acc,data)) as pool:
        list(pool.map(fit,jobs))
    print("all 24 paired blocks complete",flush=True)


if __name__=="__main__":
    main()
