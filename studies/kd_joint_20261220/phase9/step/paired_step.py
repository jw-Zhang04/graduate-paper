"""Counterfactual AdamW updates at the same points on the saved H trajectory."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import cross_entropy, log_softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"phase8"))
from mechanisms import read_pilot, protect, decisions, PREV
from fit_projected import inputs, SEEDS, target_path, project, make_targets, worker_args, init_workers
sys.path.insert(0,str(ROOT/"phase6"))
from intervene import copy_state, restore


def compare(z,labels,r,raised):
    # First three entries are the updates Q, P and H, last is the shared pre-update prediction.
    obs = decisions(z.astype(float),labels,r)
    for j,name in [(2,"Q-H"),(1,"Q-P")]:
        direct,actual,hit = [obs[m][0].astype(float)-obs[m][j] for m in ("direct","actual","hits")]
        for subset,mask in [("all",np.ones(len(r),bool)),("raised",raised),("matched",obs["matched"][3])]:
            yield dict(contrast=name,subset=subset,n=mask.sum(),direct=direct[mask].sum(),
                       actual=actual[mask].sum(),direct_down=(direct[mask]<-1e-6).sum(),
                       actual_down=(actual[mask]<-1e-6).sum(),net=hit[mask].sum())


def run(job):
    from train import tensors
    h,seed = job
    acc,labels,_,fold,targets,test = tensors
    x,y = acc[fold!=h],labels[fold!=h]
    r,raised,t = targets[h]
    hints = torch.tensor(t,dtype=torch.float32)
    torch.manual_seed(seed*101+h)
    conv = nn.Sequential(nn.Conv1d(3,12,7,2,3,bias=False),nn.BatchNorm1d(12),nn.ReLU(),
                         nn.Conv1d(12,24,5,2,2,bias=False),nn.BatchNorm1d(24),nn.ReLU())
    head = nn.Linear(48,t.shape[-1])
    params = [*conv.parameters(),*head.parameters()]
    opts = [torch.optim.AdamW(params,lr=.003,weight_decay=.01) for _ in hints]
    rng = np.random.default_rng([239,seed,h])

    def forward(a):
        b = conv(a)
        return head(torch.cat([b.mean(2),b.amax(2)],dim=1))

    steps,order = [],[]
    for epoch in range(30):
        batches = torch.tensor_split(torch.from_numpy(rng.permutation(len(y))),(len(y)+95)//96)
        for idx in batches:
            a = x[idx]
            logits = forward(a)
            ce = cross_entropy(logits,y[idx])
            soft = log_softmax(logits/2,1)
            grads = [torch.autograd.grad(.5*ce-2*(q[idx]*soft).sum(1).mean(),params,retain_graph=i<2)
                     for i,q in enumerate(hints)]
            start = [p.detach().clone() for p in params]
            z = []
            for bn in (conv[1],conv[4]):
                bn.track_running_stats = False
            for i,(opt,grad) in enumerate(zip(opts,grads,strict=True)):
                if i<2:
                    copy_state(opts[2],opt,params)
                for p,g in zip(params,grad,strict=True):
                    p.grad = g
                opt.step()
                with torch.no_grad():
                    z.append(forward(a).numpy())
                if i<2:
                    restore(params,start)
            for bn in (conv[1],conv[4]):
                bn.track_running_stats = True
            steps.append(np.stack([*z,logits.detach().numpy()]))
            order.append(idx.numpy())
        assert conv[1].num_batches_tracked.item()==conv[4].num_batches_tracked.item()==(epoch+1)*len(batches)
    ix = np.concatenate(order)
    assert (np.bincount(ix)==30).all()
    rows = list(compare(np.concatenate(steps,axis=1),y.numpy()[ix],r[ix],raised[ix]))
    conv.eval()
    with torch.no_grad():
        return rows,forward(test).numpy()


def fit(ds):
    d,raw = inputs(ds)
    pilots,_ = read_pilot(ds,d)
    targets = {}
    with np.load(target_path(ds,"tree")) as saved:
        for h in sorted(d.fold.unique()):
            tr = d[~d["eval"] & d.fold.ne(h)]
            y,u = tr.y.to_numpy(),tr.person.to_numpy()
            e,r = saved[f"e_{h}"],pilots[h,]
            a = make_targets(y,u,e,np.random.default_rng(0))[0]["H"]
            p,q = project(e,y,u),protect(e,a,y,u,r)
            i = np.arange(len(y))
            raised = (p-a)[i,r]>1e-10
            assert (q[i,r]<=a[i,r]).all() and ((q-p)[i,r][raised]<0).all()
            targets[h] = r,raised,np.stack([q,p,a])
    args = worker_args(d,raw,targets)
    args = (*args[:-1],np.concatenate([args[0],args[-1]]))
    jobs = [(h,s) for h in targets for s in SEEDS]
    out = []
    with (np.load(PREV/ds/"tree/predictions.npz") as ref,
          ProcessPoolExecutor(4,initializer=init_workers,initargs=args) as pool):
        assert ref["arms"][0]=="H"
        np.testing.assert_array_equal(SEEDS,ref["seeds"])
        for (h,s),(rows,pred) in zip(jobs,pool.map(run,jobs),strict=True):
            n = len(args[0])
            np.testing.assert_array_equal(pred[:n][args[3]!=h],ref[f"fit_{h}_{s}"][0])
            np.testing.assert_array_equal(pred[n:],ref[f"z_{h}_{s}"][0])
            out.extend(dict(dataset=ds,h=h,seed=s,**row) for row in rows)
            if s==SEEDS[-1]:
                print(ds,h,"matched H",flush=True)
    return pd.DataFrame(out)


if __name__=="__main__":
    data = pd.concat([fit(ds) for ds in ("USC","MOT")])
    data.to_csv(HERE/"pairs.csv",index=False)
    sums = data.drop(columns=["h","seed"]).groupby(["dataset","contrast","subset"]).sum()
    combined = sums.groupby(["contrast","subset"]).sum().reset_index().assign(dataset="both")
    totals = pd.concat([sums.reset_index(),combined],ignore_index=True)
    cols = ["direct","actual","direct_down","actual_down"]
    totals[cols] = totals[cols].div(totals.n,axis=0)
    totals.to_csv(HERE/"summary.csv",index=False)
    print(totals.to_string(index=False))
