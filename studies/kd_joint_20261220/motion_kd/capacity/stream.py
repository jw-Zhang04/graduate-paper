"""Replay the same augmented training stream with contemporaneous or final convolutional weights."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import sys
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.special import log_softmax

from probe import factorial,summarize
from score_width import ce,data,groups,normalized
from train_width import Student,load,replay_inputs
from objective import kl


def loss(z,y,q,w):
    a = .5*F.cross_entropy(z,y,reduction="none")-2*(q*F.log_softmax(z/2,1)).sum(1)
    return (a*w).sum()/w.sum()


def stream(job):
    d,dest,h,seed,stop = job
    x,labels,people,fold,archive,_ = ce.train.tensors
    fit = fold!=h
    x0,y = x[fit],labels[fit]
    k = int(labels.max())+1
    batches,views,states = replay_inputs(x0,h,seed,stop,k)
    w = torch.from_numpy(ce.weights(people[fit],y.numpy(),k).astype("float32"))
    q = {a:torch.from_numpy(archive[a+str(h)]) for a in "HE"}
    ref = archive["reference"].copy()
    ref[fit] = archive["E"+str(h)]
    ref = normalized(ref)
    parts = list(groups(d,h))
    rows = []
    for encoder,other in ("HE","EH"):
        path = dest/f"fold{h}_{seed}"/f"base_{encoder}50_{stop}.pt"
        frozen,meta = load(path)
        assert set(meta["people"])==set(people[fit])
        frozen.train().requires_grad_(False)
        torch.manual_seed(101*seed+h)
        live = Student("motion",k)
        # The auxiliary heads receive gradients only through their own linear maps.
        shadow = deepcopy(live.head)
        static = {a:deepcopy(live.head) for a in "HE"}
        blocks = [live,shadow,*static.values()]
        opt = torch.optim.AdamW([p for block in blocks for p in block.parameters()],lr=.003,weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.0003)
        hidden = []
        def capture(layer,args):
            hidden.append(args[0].detach())
        hooks = [model.head.register_forward_pre_hook(capture) for model in (live,frozen)]
        for j,i in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            torch.set_rng_state(states[j])
            z = live(views[j])
            torch.set_rng_state(states[j])
            frozen(views[j])
            now,end = hidden
            hidden.clear()
            loss(z,y[i],q[encoder][i],w[i]).backward()
            loss(shadow(now),y[i],q[other][i],w[i]).backward()
            for a in "HE":
                loss(static[a](end),y[i],q[a][i],w[i]).backward()
            opt.step()
            schedule.step()
        for hook in hooks:
            hook.remove()
        original,_ = load(path)
        assert all(torch.equal(p,original.state_dict()[name]) for name,p in live.state_dict().items())
        assert all(torch.equal(a,b) for a,b in zip(original.parameters(),frozen.parameters(),strict=True))
        with torch.no_grad():
            hook = original.head.register_forward_pre_hook(capture)
            z = torch.cat([original(xx) for xx in x.split(768)])
            hook.remove()
            outputs = [("stream",encoder,z),("stream",other,torch.cat([shadow(f) for f in hidden]))]
            outputs += [("final",a,torch.cat([static[a](f) for f in hidden])) for a in "HE"]
            for mode,head,logits in outputs:
                z = logits.numpy().astype(float)
                gap = kl(ref,log_softmax(z/2,axis=1))
                for v,u,i,truth,weights in parts:
                    f1,nll = ce.train.by_person(z[i],truth,people[i])
                    rows.append([v,h,u,seed,"base",mode,encoder,head,f1,nll,weights@gap[i]])
    return rows


def report(s,dest):
    keys = ["view","fold","person","seed","width"]
    metrics = ["F1","NLL","KL"]
    orig = pd.read_csv(dest/"scores.csv.gz").query("stop=='common' and width=='base'")
    results = {}
    for mode,g in s.groupby("mode"):
        grid = g.pivot(index=keys,columns=["encoder","head"],values=metrics)
        hh,he,eh,ee = [grid.xs((a,b),axis=1,level=(1,2)) for a in "HE" for b in "HE"]
        if mode=="stream":
            for name,t in [("H50",hh),("E50",ee)]:
                vals = orig[orig.arm==name].set_index(keys)[metrics].sort_index()
                assert vals.index.equals(t.index)
                np.testing.assert_allclose(t,vals,atol=1e-9,rtol=0)
        for term,vals in factorial(hh,he,eh,ee).items():
            results[mode+"_"+term] = vals
    results["final-stream_head"] = results["final_head"]-results["stream_head"]
    summarize(results,dest/"stream_effects.csv")


if __name__=="__main__":
    ds = sys.argv[1]
    d,raw,dest,source = data(ds)
    steps = pd.read_csv(dest/"steps.csv",index_col="fold").common
    with np.load(source/"targets.npz") as z:
        archive = {name:z[name] for name in ["reference"]+[a+str(h) for a in "HE" for h in steps.index]}
    args = ce.worker_args(d.assign(**{"eval":False}),raw,archive)
    jobs = [(d,dest,h,seed,stop) for seed in ce.SEEDS for h,stop in steps.items()]
    with ProcessPoolExecutor(6,initializer=ce.init_workers,initargs=args) as pool:
        rows = sum(pool.map(stream,jobs),[])
    s = pd.DataFrame(rows,columns="view fold person seed width mode encoder head F1 NLL KL".split())
    s.to_csv(dest/"stream.csv.gz",index=False)
    report(s,dest)
