"""Paired width and supervision study. Replay the reference augmentation stream at every width."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
sys.path.insert(0,str(HERE.parent))
from run import OUT as FIRST, ce, pools
from model import Student, augment, load

WIDTHS = {"base":1, "wide":2, "small":.5}
ARMS = ("CE","D25","D50","H25","H50","E25","E50")
ROUTES = ("EH50","HE50")


def inventory(n_classes, dest):
    rows = []
    for width,factor in WIDTHS.items():
        net = Student("motion",n_classes,width=factor)
        length, macs = 100, net.head.in_features*n_classes
        for layer in net.conv:
            if isinstance(layer,torch.nn.Conv1d):
                length = (length+1)//2
                macs += length*layer.weight.numel()
        rows.append((width,factor,sum(p.numel() for p in net.parameters()),macs))
    pd.DataFrame(rows,columns="width factor parameters conv_head_MAC".split()).to_csv(dest/"models.csv",index=False)


def replay_inputs(x, h, seed, n, classes):
    torch.manual_seed(101*seed+h)
    model = Student("motion",classes)
    order = ce.batches(len(x),np.random.default_rng([239,seed,h]))
    batches = torch.from_numpy(np.stack([next(order) for _ in range(n)]))
    views = torch.empty((n,96,3,100))
    states = []
    for i,batch in enumerate(batches):
        views[i] = augment(x[batch])
        states.append(torch.get_rng_state())
        model.drop(torch.ones((96,model.head.in_features)))
    return batches,views,states


def verify_existing(net,h,seed,arm,step):
    if arm.endswith("25"):
        p = FIRST.parent/"factors"/"results"/f"fold{h}_{seed}"/f"T2_25_{arm[0]}.pt"
    else:
        p = FIRST/("CE" if arm=="CE" else arm[0])/f"{step}_fold{h}_{seed}.pt"
    old = torch.load(p,weights_only=True,map_location="cpu")
    assert old["held"]==[h] and old["step"]==step
    assert all(torch.equal(x,old["state"][k]) for k,x in net.state_dict().items()), p


def route_gradients(net,body,head,check):
    if check:
        params = tuple(net.parameters())
        encoder = torch.autograd.grad(body,params,retain_graph=True)
        classifier = torch.autograd.grad(head,params,retain_graph=True)
        assert params[-2] is net.head.weight and params[-1] is net.head.bias
    replacement = torch.autograd.grad(head,tuple(net.head.parameters()),retain_graph=True)
    body.backward()
    net.head.weight.grad,net.head.bias.grad = replacement
    if check:
        for p,g in zip(params,encoder[:-2]+classifier[-2:],strict=True):
            assert torch.equal(p.grad,g)


def fit(job):
    ds,dest,h,seed,steps,decay,widths,arms = job
    start = monotonic()
    raw,labels,person,fold,scores,_ = ce.train.tensors
    keep = fold!=h
    x,y,u = raw[keep],labels[keep],person[keep]
    assert set(u).isdisjoint(person[~keep]) and len(torch.unique(y))==len(torch.unique(labels))
    classes = int(labels.max())+1
    w = torch.from_numpy(ce.weights(u,y.numpy(),classes).astype("float32"))
    n = max(steps)
    batches,views,states = replay_inputs(x,h,seed,n,classes)
    assert batches[:min(steps)].unique().numel()==len(x)
    path = dest/f"fold{h}_{seed}"
    path.mkdir(exist_ok=True)
    for width in widths:
        for arm in arms:
            torch.manual_seed(101*seed+h)
            extra = {}
            net = Student("motion",classes,width=WIDTHS[width])
            opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
            lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,decay,eta_min=.0003)
            if width!="base":
                # The three dropout shapes consume different numbers of random draws.
                torch.manual_seed(101*seed+h+10000000)
            if arm!="CE":
                if arm=="PSD":
                    import subset
                    warm = n//10
                    assert n%10==0 and width=="base"
                target = "E50" if arm=="PSD" else arm
                alpha = int(target[-2:])/100
                q = torch.from_numpy(scores[target[0]+str(h)])
                assert q.shape==(len(y),classes) and q.dtype==torch.float32
                if arm in ROUTES:
                    head_q = torch.from_numpy(scores[arm[1]+str(h)])
                    assert head_q.shape==q.shape and head_q.dtype==q.dtype
            for i,batch in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                if arm=="PSD" and i==warm:
                    cut,extra["psd"] = subset.calibrate(net,x,y,q,w,101*seed+h+20000000)
                if width=="base":
                    torch.set_rng_state(states[i])
                z = net(views[i])
                loss = F.cross_entropy(z,y[batch],reduction="none")
                if arm!="CE":
                    log_s = torch.log_softmax(z/2,1)
                    hard = (1-alpha)*loss
                    loss = hard-4*alpha*(q[batch]*log_s).sum(1)
                batch_loss = (loss*w[batch]).sum()/w[batch].sum()
                if arm in ROUTES:
                    second = hard-4*alpha*(head_q[batch]*log_s).sum(1)
                    route_gradients(net,batch_loss,(second*w[batch]).sum()/w[batch].sum(),i==0)
                elif arm=="PSD" and i>=warm:
                    weights = w[batch]/w[batch].sum()
                    soft = -4*alpha*(q[batch]*log_s).sum(1)
                    subset.update(net,cut,weights@hard,weights@soft,i==warm)
                else:
                    batch_loss.backward()
                opt.step()
                if i<decay:
                    lr.step()
                if i+1 in steps:
                    assert torch.isfinite(loss).all()
                    if ds=="MOT" and width=="base" and arm in ARMS and i+1==steps[0]:
                        verify_existing(net,h,seed,arm,i+1)
                    torch.save(dict(arm="motion",classes=classes,width=WIDTHS[width],ds=ds,condition=arm,
                                    seed=seed,step=i+1,n=len(x),held=[h],people=np.unique(u).tolist(),
                                    state=net.state_dict(),**extra),path/f"{width}_{arm}_{i+1}.pt")
        print(ds,h,seed,width,round(monotonic()-start),"s",flush=True)


def run(ds,d,raw,targets,steps,decay,dest,widths=tuple(WIDTHS),arms=ARMS,workers=8):
    assert d.groupby("person").fold.nunique().eq(1).all() and len(d)==len(raw)
    dest.mkdir(exist_ok=True,parents=True)
    if arms==ARMS:
        inventory(d.y.nunique(),dest)
        pd.DataFrame([(h,*nums) for h,nums in steps.items()],
                     columns=["fold","common","late"]).to_csv(dest/"steps.csv",index=False)
    inputs = ce.worker_args(d.assign(**{"eval":False}),raw,targets)
    jobs = [(ds,dest,h,seed,st,decay,widths,arms) for seed in ce.SEEDS for h,st in steps.items()]
    with ProcessPoolExecutor(workers,initializer=ce.init_workers,initargs=inputs) as executor:
        list(executor.map(fit,jobs))
    print(ds,"done",len(jobs)*len(widths)*len(arms),"trajectories",flush=True)


if __name__=="__main__":
    d, raw = pools.build("MOT",verify=True)
    steps = pd.read_csv(FIRST/"stops.csv",index_col="fold").CE.to_dict()
    assert steps=={0:400,1:600,2:350,3:300}
    with np.load(FIRST/"targets.npz") as z:
        raw_targets = {a+str(h):z[a+str(h)] for a in "DHE" for h in steps}
    run("MOT",d,raw,raw_targets,{h:(t,900) for h,t in steps.items()},600,OUT)
