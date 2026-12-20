"""Reconstruct one published KD-HAR UCI setting and add paired D and H controls."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE.parents[3] / "experiments/uci_kd_thesis"))
from run import read_split, CHANNELS

METHODS = ("CE", "D", "H", "E")
SEEDS = (42, 43, 44)
TEST = [2, 4, 9, 10, 12, 13, 18, 20, 24]
GRID = range(5, 31, 5)


def load(split):
    x, y, u = read_split(split)
    ix = [CHANNELS.index(f"{s}_{a}") for s in ("total_acc", "body_gyro") for a in "xyz"]
    if split == "train":
        assert len(u) == 7352 and set(u) == set(range(1,31)) - set(TEST)
    else:
        assert len(u) == 2947 and set(u) == set(TEST)
    return torch.tensor(x[:, ix], device="cuda"), y.cuda(), torch.tensor(u,device="cuda")


def model(teacher):
    widths = (224,224,128,128) if teacher else (32,64)
    layers = []
    prev = 6
    for j, width in enumerate(widths):
        layers.extend([nn.ConstantPad1d((7,8),0), nn.Conv1d(prev,width,16),
                       nn.BatchNorm1d(width,eps=.001,momentum=.01), nn.ReLU()])
        if teacher and j%2 or not teacher and j==0:
            layers.append(nn.MaxPool1d(4 if teacher else 2))
        prev = width
    if teacher:
        layers.extend([nn.Flatten(), nn.Linear(128*8,30),nn.ReLU(),nn.Dropout(.2),nn.Linear(30,6)])
    else:
        layers.extend([nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(.05),nn.Linear(64,16),
                       nn.BatchNorm1d(16,eps=.001,momentum=.01),nn.ReLU(),nn.Linear(16,6)])
    net = nn.Sequential(*layers)
    for layer in net:
        if isinstance(layer,(nn.Conv1d,nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    count = sum(v.numel() for n,v in net.state_dict().items() if not n.endswith("num_batches_tracked"))
    assert count == (1579672 if teacher else 37526), count
    return net.cuda()


@torch.no_grad()
def predict(net,x):
    net.eval()
    z = torch.cat([net(b) for b in x.split(256)])
    assert torch.isfinite(z).all()
    return z


def targets(z,y):
    e = z.double().softmax(1)
    d = torch.stack([e[y==c].mean(0) for c in range(6)])[y]
    off = d.masked_fill(F.one_hot(y,6).bool(),0)
    h = (1-e.gather(1,y[:,None]))*off/off.sum(1,keepdim=True)
    h.scatter_(1,y[:,None],e.gather(1,y[:,None]))
    assert torch.equal(e.gather(1,y[:,None]),h.gather(1,y[:,None]))
    for q in (d,h,e):
        torch.testing.assert_close(q.sum(1),torch.ones_like(q[:,0]),atol=1e-12,rtol=0)
        for c in range(6):
            torch.testing.assert_close(q[y==c].mean(0),e[y==c].mean(0),atol=1e-12,rtol=0)
    return dict(CE=None,D=d.float(),H=h.float(),E=e.float())


def metrics(net,data):
    x,y,u = data
    z = predict(net,x)
    nll = F.cross_entropy(z,y,reduction="none")
    acc = (z.argmax(1)==y).float()*100
    # CPU aggregation over subjects avoids CUDA launch overhead in the training loop.
    m = pd.DataFrame(dict(person=u.cpu(),nll=nll.cpu(),accuracy=acc.cpu())).groupby("person").mean()
    return m.nll.mean(),m.accuracy.mean()


def fit(method, seed, data, epochs, hint, log, validation=None):
    x,y,_ = data
    teacher = method=="teacher"
    torch.manual_seed(seed)
    net = model(teacher)
    weights = [p for p in net.parameters() if p.ndim>1]
    biases = [p for p in net.parameters() if p.ndim==1]
    # Adam's coupled decay produces the gradient of lambda * sum(kernel ** 2).
    optim = torch.optim.Adam([dict(params=weights,weight_decay=.001 if teacher else .002),
                               dict(params=biases)],lr=.001,eps=1e-7,fused=True)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    best,selected,saved = float("inf"),None,None
    for epoch in range(1,epochs+1):
        net.train()
        for idx in torch.randperm(len(y),generator=generator,device="cuda").split(256):
            optim.zero_grad(set_to_none=True)
            z = net(x[idx])
            loss = F.cross_entropy(z,y[idx])
            if hint is not None:
                loss = .2*loss+.8*F.kl_div(z.log_softmax(1),hint[idx],reduction="batchmean")
            loss.backward()
            optim.step()
        if epoch not in GRID:
            continue
        m = metrics(net,data)
        log.append([len(y),method,seed,epoch,"train",*m])
        if validation is None:
            continue
        v = metrics(net,validation)
        log.append([len(y),method,seed,epoch,"validation",*v])
        if teacher and v[0]<best:
            best,selected = v[0],epoch
            saved = {k:p.cpu() for k,p in net.state_dict().items()}
        print(f"{monotonic()-start:.1f}s {method} {epoch} train {m[0]:.4f} valid {v[0]:.4f} acc {v[1]:.2f}",flush=True)
    if saved is not None:
        net.load_state_dict(saved)
    print(f"{monotonic()-start:.1f}s {method} {seed} finished {epochs}",flush=True)
    return net,selected


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    full = load("train")
    val = torch.isin(full[2],torch.tensor([3,28,29,30],device="cuda"))
    assert val.sum()==1450
    dev,valid = [tuple(x[mask] for x in full) for mask in (~val,val)]
    log = []
    columns = "n method seed epoch split nll accuracy".split()
    teacher,te = fit("teacher",42,dev,30,None,log,valid)
    hints = targets(predict(teacher,dev[0]),dev[1])
    for m in METHODS:
        fit(m,42,dev,30,hints[m],log,valid)
    pilot = pd.DataFrame(log,columns=columns)
    v = pilot[(pilot.split=="validation") & (pilot.method!="teacher")]
    table = v.pivot(index="epoch",columns="method",values="nll")
    assert table.shape==(6,4) and np.isfinite(table.to_numpy()).all()
    se = int(table.mean(1).idxmin())
    print("Teacher and student epochs",te,se,flush=True)
    pilot.to_csv(OUT/"curves.csv",index=False)
    teacher,_ = fit("teacher",42,full,te,None,log)
    hints = targets(predict(teacher,full[0]),full[1])
    nets = [fit(m,seed,full,se,hints[m],log)[0] for seed in SEEDS for m in METHODS]
    pd.DataFrame(log,columns=columns).to_csv(OUT/"curves.csv",index=False)
    print("All fits frozen, evaluating test",flush=True)
    x,y,u = load("test")
    logits = torch.stack([predict(net,x) for net in nets]).reshape(len(SEEDS),len(METHODS),len(y),6)
    np.savez_compressed(OUT/"predictions.npz",logits=logits.cpu().numpy(),
                        teacher_logits=predict(teacher,x).cpu().numpy(),
                        methods=METHODS,seeds=SEEDS,person=u.cpu().numpy(),labels=y.cpu().numpy(),
                        teacher_epoch=te,student_epoch=se,temperature=1)


if __name__=="__main__":
    start = monotonic()
    main()
