"""Replicate the PyTorch tutorial's soft targets on CIFAR-10 with paired D, H and E.

Original recipe by Alexandros Chariton, see protocol.md for links and changes.
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
SEEDS = (42, 43, 44)
METHODS = ("CE", "D", "H", "E")
BATCH = 128
T = 2


def inputs(training):
    ds = datasets.CIFAR10(HERE.parents[3]/"data"/"cifar10", train=training, download=True)
    assert len(ds) == (50000 if training else 10000)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous().float().div_(255)
    x = transforms.Normalize((.485, .456, .406), (.229, .224, .225), inplace=True)(x)
    y = torch.tensor(ds.targets)
    assert (torch.bincount(y) == len(ds)//10).all() and torch.isfinite(x).all()
    return x.cuda(), y.cuda()


def model(teacher):
    widths, hidden = ((128, 64, 64, 32), 512) if teacher else ((16, 16), 256)
    layers = []
    previous = 3
    for i, width in enumerate(widths, 1):
        layers.extend([nn.Conv2d(previous, width, 3, padding=1), nn.ReLU()])
        if i % (len(widths)//2) == 0:
            layers.append(nn.MaxPool2d(2))
        previous = width
    net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(previous*8*8, hidden),
                        nn.ReLU(), nn.Dropout(.1), nn.Linear(hidden, 10))
    assert sum(p.numel() for p in net.parameters()) == (1186986 if teacher else 267738)
    return net.cuda()


@torch.no_grad()
def predict(net, x):
    net.eval()
    return torch.cat([net(b) for b in x.split(BATCH)])


def targets(logits, y):
    # Average after softening, then distribute each example's remaining mass.
    e = F.softmax(logits/T, dim=1).double()
    d = torch.stack([e[y == j].mean(0) for j in range(10)])[y]
    idx = torch.arange(len(y), device=y.device)
    p = e[idx, y]
    h = d * ((1-p)/(1-d[idx, y]))[:, None]
    h[idx, y] = p
    for arm in [e, h, d]:
        assert (arm >= 0).all() and (arm <= 1).all()
        torch.testing.assert_close(arm.sum(1), torch.ones_like(p), atol=3e-7, rtol=0)
        for j in range(10):
            torch.testing.assert_close(arm[y == j].mean(0), e[y == j].mean(0), atol=1e-12, rtol=0)
    return {"CE": None, "E": e.float(), "D": d.float(), "H": h.float()}


def fit(arm, seed, x, y, target, snapshots):
    torch.manual_seed(seed)
    net = model(arm == "teacher")
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    sampler = DataLoader(range(len(y)), batch_size=BATCH, shuffle=True)
    history = []
    for epoch in range(1, 11):
        net.train()
        total = torch.zeros((), device=x.device)
        for idx in sampler:
            idx = idx.cuda()
            optimizer.zero_grad()
            z = net(x[idx])
            loss = F.cross_entropy(z, y[idx])
            if target is not None:
                kl = F.kl_div(F.log_softmax(z/T, dim=1), target[idx], reduction="batchmean")
                loss = .75*loss + .25*T*T*kl
            loss.backward()
            optimizer.step()
            total += loss.detach()
        snapshots[seed, arm, epoch] = {k: v.cpu() for k,v in net.state_dict().items()}
        z = predict(net, x)
        acc = 100*(z.argmax(1) == y).double().mean().item()
        nll = F.cross_entropy(z, y).item()
        assert np.isfinite(nll)
        history.append(dict(seed=seed, method=arm, epoch=epoch, objective=total.item()/len(sampler),
                            train_accuracy=acc, train_nll=nll))
        if epoch in (1,5,10):
            print(f"{monotonic()-start:.0f}s {seed} {arm} {epoch}/10, train NLL {nll:.4f}, "
                  f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    return history, z


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    x, y = inputs(True)
    snapshots = {}
    history, t = fit("teacher", 42, x, y, None, snapshots)
    hints = targets(t, y)
    for seed in SEEDS:
        for arm in METHODS:
            values, _ = fit(arm, seed, x, y, hints[arm], snapshots)
            history.extend(values)
    assert len(snapshots) == len(history) == 130
    del x, y, hints
    print("All fits frozen. Scoring test set.", flush=True)
    test, labels = inputs(False)
    data = np.empty((len(SEEDS), len(METHODS), len(test), 10), dtype=np.float32)
    nets = {key: model(key) for key in (True,False)}
    for row in history:
        seed, arm, epoch = row["seed"], row["method"], row["epoch"]
        net = nets[arm == "teacher"]
        net.load_state_dict(snapshots.pop((seed, arm, epoch)))
        z = predict(net, test)
        row["test_accuracy"] = 100*(z.argmax(1) == labels).double().mean().item()
        row["test_nll"] = F.cross_entropy(z, labels).item()
        if epoch == 10:
            if arm == "teacher":
                teacher = z.cpu().numpy()
            else:
                data[SEEDS.index(seed), METHODS.index(arm)] = z.cpu().numpy()
    df = pd.DataFrame(history)
    assert np.isfinite(df.test_nll).all() and not snapshots
    df.to_csv(OUT/"curves.csv", index=False)
    np.savez_compressed(OUT/"predictions.npz", logits=data, teacher_logits=teacher,
                        labels=labels.cpu().numpy(), methods=METHODS, seeds=SEEDS)
    print(df[df.epoch == 10].round(4).to_string(index=False))


if __name__ == "__main__":
    start = monotonic()
    main()
