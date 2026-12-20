"""MNIST full-class experiment from Hinton et al. §3 with matched D and H controls."""
import os
import argparse
from pathlib import Path
from time import monotonic

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
DATA = HERE.parents[3]/"data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
METHODS = ("CE","D","H","E")
SEEDS = (42,43,44)


def load(train):
    ds = MNIST(DATA,train=train,download=True)
    return ds.data.flatten(1).to(DEVICE,torch.float32)/255,ds.targets.to(DEVICE)


def network(teacher):
    width = 1200 if teacher else 800
    layers = [nn.Dropout(.2)] if teacher else []
    for k in [784,width]:
        layers.extend([nn.Linear(k,width),nn.ReLU()])
        if teacher:
            layers.append(nn.Dropout(.5))
    return nn.Sequential(*layers,nn.Linear(width,10)).to(DEVICE)


@torch.no_grad()
def predict(model,x):
    model.eval()
    return torch.cat([model(b) for b in x.split(1024)])


def targets(model,x,y,temperature):
    q = (predict(model,x).double()/temperature).softmax(1)
    mean = torch.stack([q[y==k].mean(0) for k in range(10)])
    d = mean[y]
    i = torch.arange(len(y),device=DEVICE)
    h = d*((1-q[i,y])/(1-d[i,y]))[:,None]
    h[i,y] = q[i,y]
    for t in (d,h,q):
        torch.testing.assert_close(t.sum(1),torch.ones_like(q[:,0]))
        torch.testing.assert_close(torch.stack([t[y==k].mean(0) for k in range(10)]),
                                   mean,atol=1e-12,rtol=0)
    return {"CE":None,"D":d.float(),"H":h.float(),"E":q.float()}


def fit(arm,seed,x,y,soft,validation,log,T=20,hard=.1):
    teacher = arm=="teacher"
    torch.manual_seed(seed)
    net = network(teacher)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    epochs = 60 if teacher else 30
    opt = torch.optim.Adam(net.parameters(),lr=.001,fused=DEVICE=="cuda")
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00001)
    if teacher:
        padded = F.pad(x.view(-1,28,28),(2,2,2,2)).flatten(1)
        r = torch.arange(28,device=DEVICE)
        grid = (32*r[:,None]+r).flatten()
        hidden = [m.weight for m in net if isinstance(m,nn.Linear)][:-1]
    for epoch in range(1,epochs+1):
        net.train()
        for j in torch.randperm(len(x),generator=gen,device=DEVICE).split(256):
            if teacher:
                dy,dx = torch.randint(5,(2,len(j),1),device=DEVICE)
                batch = padded[j].gather(1,grid+32*dy+dx)
            else:
                batch = x[j]
            opt.zero_grad(set_to_none=True)
            z = net(batch)
            loss = F.cross_entropy(z,y[j])
            if soft is not None:
                loss = hard*loss + (1-hard)*T*T*F.cross_entropy(z/T,soft[j])
            loss.backward()
            opt.step()
            if teacher:
                with torch.no_grad():
                    for w in hidden:
                        w.renorm_(2,0,15**.5)
        lr.step()
        if epoch%5==0:
            for split,(images,labels) in [("train",(x,y)),("validation",validation)]:
                if images is None:
                    continue
                logits = predict(net,images)
                assert torch.isfinite(logits).all()
                log.append((len(y),arm,seed,epoch,split,F.cross_entropy(logits,labels).item(),
                            (logits.argmax(1)==labels).float().mean().item()*100))
            if epoch%15==0:
                print(len(y),arm,seed,epoch,log[-1][-3:],f"{monotonic()-start:.1f}s",flush=True)
    return net


def main(har_loss):
    T,hard,suffix = (2,.5,"_matched") if har_loss else (20,.1,"")
    if har_loss:
        assert (OUT/"predictions.npz").is_file(), "Run the original MNIST experiment first"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    print(DEVICE,torch.__version__,flush=True)
    OUT.mkdir(exist_ok=True)
    x,y = load(True)
    assert x.shape==(60000,784)
    dev,val = train_test_split(np.arange(len(y)),test_size=5000,random_state=42,stratify=y.cpu())
    assert not np.intersect1d(dev,val).size
    history = []
    for pilot in (True,False):
        tx,ty = (x[dev],y[dev]) if pilot else (x,y)
        valid = (x[val],y[val]) if pilot else (None,None)
        teacher = fit("teacher",42,tx,ty,None,valid,history)
        hints = targets(teacher,tx,ty,T)
        models = []
        arms = METHODS[1:] if har_loss else METHODS
        for seed in (SEEDS[:1] if pilot else SEEDS):
            for m in arms:
                models.append(fit(m,seed,tx,ty,hints[m],valid,history,T,hard).cpu())
            pd.DataFrame(history,columns="n method seed epoch split nll accuracy".split()).to_csv(
                OUT/f"curves{suffix}.csv",index=False)
    test,labels = load(False)
    assert test.shape==(10000,784)
    z = torch.stack([predict(net.to(DEVICE),test).cpu() for net in models])
    z = z.view(len(SEEDS),len(arms),len(test),10)
    ref = predict(teacher,test).cpu()
    if har_loss:
        with np.load(OUT/"predictions.npz") as prev:
            np.testing.assert_array_equal(prev["teacher_logits"],ref.numpy())
            np.testing.assert_array_equal(prev["labels"],labels.cpu().numpy())
            np.testing.assert_array_equal(prev["methods"],METHODS)
            np.testing.assert_array_equal(prev["seeds"],SEEDS)
            z = torch.cat([torch.from_numpy(prev["logits"][:,:1]),z],dim=1)
    assert torch.isfinite(z).all() and torch.isfinite(ref).all()
    np.savez_compressed(OUT/f"predictions{suffix}.npz",logits=z.numpy(),teacher_logits=ref.numpy(),
                        labels=labels.cpu().numpy(),seeds=SEEDS,methods=METHODS,temperature=T)
    print("Teacher errors",int((ref.argmax(-1)!=labels.cpu()).sum()),METHODS,
          (z.argmax(-1)!=labels.cpu()).sum(-1).tolist(),flush=True)


if __name__=="__main__":
    start = monotonic()
    cli = argparse.ArgumentParser()
    cli.add_argument("--har-loss",action="store_true")
    main(cli.parse_args().har_loss)
