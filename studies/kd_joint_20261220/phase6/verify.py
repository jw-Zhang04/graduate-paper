"""Independent ordinary backward replay of saved choices. Does not regenerate the choices."""
from intervene import OUT, PREV, FIRST, load_data, shared, worker_args
from fit import SECOND
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import cross_entropy, log_softmax


def check(ds,tag,d,raw):
    dest = OUT/ds/tag
    fit = d[~d["eval"] & (d.fold!=0)]
    data = (FIRST if tag=="tree" else SECOND)/"results"/ds
    with np.load(data/("targets.npz" if tag=="tree" else "teachers.npz")) as targets:
        q = targets["e_0"]
    a, y, _, fold, _, test = worker_args(d,raw,{})
    x,y = torch.tensor(a[fold!=0]),torch.tensor(y[fold!=0])
    f,u = (torch.tensor(shared(q,df)[0],dtype=torch.float32)
           for df in [fit.assign(person=fit.fold),fit])
    trace = pd.read_csv(dest/"steps.csv.gz").query("v==-1 and h==0 and seed==9101")
    for arm in ("Gate","Shuffle"):
        rows = trace[trace.arm==arm].set_index(["epoch","batch"],verify_integrity=True)
        torch.manual_seed(9101*101)
        conv = nn.Sequential(nn.Conv1d(3,12,7,2,3,bias=False),nn.BatchNorm1d(12),nn.ReLU(),
                             nn.Conv1d(12,24,5,2,2,bias=False),nn.BatchNorm1d(24),nn.ReLU())
        head = nn.Linear(48,u.shape[1])
        opt = torch.optim.AdamW([*conv.parameters(),*head.parameters()],lr=.003,weight_decay=.01)
        def forward(data):
            m = conv(data)
            return head(torch.cat([m.mean(2),m.amax(2)],dim=1))
        gen = np.random.default_rng([239,9101,0])
        for epoch in range(1,31):
            parts = np.array_split(gen.permutation(len(y)),(len(y)+95)//96)
            for j,indices in enumerate(parts):
                ix = torch.tensor(indices)
                pick = rows.loc[(epoch,j)]
                opt.zero_grad(set_to_none=True)
                z = forward(x[ix])
                if j==0 and epoch in (1,15,30):
                    # Double precision check of the finite target difference and its derivative.
                    logits = z.detach().double().requires_grad_()
                    hf,hu = (torch.tensor(shared(q,g)[0][indices]) for g in (fit.assign(person=fit.fold),fit))
                    delta = -2*((hu-hf)*log_softmax(logits/2,1)).sum(1).mean()
                    torch.testing.assert_close(delta,-((hu-hf)*logits).sum(1).mean(),atol=1e-12,rtol=0)
                    grad = torch.autograd.grad(delta,logits)[0]
                    torch.testing.assert_close(grad,(hf-hu)/len(ix),atol=1e-14,rtol=0)
                target = u if pick.use_hu else f
                loss = .5*cross_entropy(z,y[ix])-2*(target[ix]*log_softmax(z/2,1)).sum(1).mean()
                loss.backward()
                opt.step()
        conv.eval()
        with np.load(dest/"predictions.npz") as a, torch.no_grad():
            expect = a["z_0_9101"][list(a["arms"]).index(arm)]
            np.testing.assert_array_equal(forward(torch.tensor(test)).numpy(),expect)
        print(ds,tag,arm,"ordinary training exactly restored",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for dataset in ("USC","MOT"):
        index,raw = load_data(dataset)
        for teacher in ("tree","deep"):
            check(dataset,teacher,index,raw)
