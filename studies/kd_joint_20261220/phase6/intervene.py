"""Paired AdamW steps on the same training batch. Only the non-target profile changes."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
PREV = HERE.parent / "phase5"
sys.path.insert(0, str(PREV))
from fit import prepare, shared, init_workers, worker_args, load_data, FIRST, SEEDS, GRID
from train import by_person
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import cross_entropy, log_softmax

METHODS = ("Hu", "Gate", "Shuffle")
STEP = ("h v seed arm epoch batch size use_hu ce_before ce_f ce_u next_f next_u "
        "logit_dot grad_dot step_prediction grad_cos residual_ratio").split()
CURVE = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()


def flat(xs):
    return torch.cat([x.detach().reshape(-1) for x in xs]).double()


@torch.no_grad()
def copy_state(src, dst, params):
    # Both optimizers share parameter objects. Only the chosen state survives the step.
    for p in params:
        for key, value in src.state[p].items():
            if key in dst.state[p]:
                dst.state[p][key].copy_(value)
            else:
                dst.state[p][key] = value.clone()


@torch.no_grad()
def restore(params, values):
    for p, value in zip(params, values):
        p.copy_(value)


def permute(plan, batches, rng):
    out = plan.copy()
    sizes = np.array(list(map(len, batches)))
    for n in np.unique(sizes):
        j = sizes == n
        out[j] = rng.permutation(plan[j])
        assert out[j].sum() == plan[j].sum()
    return out


def run_job(job):
    from train import tensors
    h, v, seed = job
    held = (h,) if v < 0 else tuple(sorted((h, v)))
    tag = h if v < 0 else 10+10*held[0]+held[1]
    acc, labels, person, fold, hints, test = tensors
    use = ~np.isin(fold, held)
    x, y = acc[use], labels[use]
    assert set(person[use]).isdisjoint(person[~use])
    f, u = (torch.tensor(hints[held, arm], dtype=torch.float32) for arm in ("Hf","Hu"))
    np.testing.assert_array_equal(f.gather(1,y[:,None]),u.gather(1,y[:,None]))
    rng = np.random.default_rng([239,seed,tag])
    orders = [torch.tensor_split(torch.from_numpy(rng.permutation(len(y))), (len(y)+95)//96)
              for _ in range(GRID[-1])]
    assert min(map(len,orders)) > 1
    shuffle = np.random.default_rng([614,seed,tag])
    plans, steps, curves, predictions = [], [], [], []
    for method in METHODS if v < 0 else METHODS[1:]:
        torch.manual_seed(seed*101 + tag)
        conv = nn.Sequential(nn.Conv1d(3,12,7,2,3,bias=False),nn.BatchNorm1d(12),nn.ReLU(),
                             nn.Conv1d(12,24,5,2,2,bias=False),nn.BatchNorm1d(24),nn.ReLU())
        head = nn.Linear(48,f.shape[1])
        params = [*conv.parameters(),*head.parameters()]
        opt, twin = (torch.optim.AdamW(params,lr=.003,weight_decay=.01) for _ in range(2))

        def forward(data):
            a = conv(data)
            return head(torch.cat([a.mean(2),a.amax(2)],dim=1))

        def update(optimizer, grads):
            for p, g in zip(params,grads):
                p.grad = g
            optimizer.step()

        @torch.no_grad()
        def probe(idx):
            return cross_entropy(forward(x[idx]).double(),y[idx]).item()

        for ep,batches in enumerate(orders,1):
            conv.train()
            mask = np.zeros(len(batches),dtype=bool)
            if method=="Shuffle":
                mask = permute(plans[ep-1],batches,shuffle)
            for j,idx in enumerate(batches):
                logits = forward(x[idx])
                ce = cross_entropy(logits,y[idx])
                def loss(q):
                    return .5*ce - 2*(q[idx]*log_softmax(logits/2,1)).sum(1).mean()

                if method=="Shuffle":
                    update(opt,torch.autograd.grad(loss(u if mask[j] else f),params))
                    continue

                # Both candidates see the identical batch, BN update and optimizer history.
                gc = flat(torch.autograd.grad(ce,params,retain_graph=True))
                gf = torch.autograd.grad(loss(f),params,retain_graph=True)
                gu = torch.autograd.grad(loss(u),params)
                residual = flat(gu)-flat(gf)
                dot = gc @ residual
                cos = dot/(gc.norm()*residual.norm()).clamp_min(1e-30)
                ratio = residual.norm()/gc.norm().clamp_min(1e-30)
                logit_dot = (logits.detach().double().softmax(1)*(f[idx]-u[idx]).double()).sum()/len(idx)**2
                next_idx = batches[(j+1)%len(batches)]
                start = [p.detach().clone() for p in params]
                copy_state(opt,twin,params)
                for bn in (conv[1],conv[4]):
                    bn.track_running_stats = False
                update(twin,gf)
                after_f = [p.detach().clone() for p in params]
                cf,nf = probe(idx),probe(next_idx)
                restore(params,start)
                update(opt,gu)
                cu,nu = probe(idx),probe(next_idx)
                for bn in (conv[1],conv[4]):
                    bn.track_running_stats = True
                pred = gc @ (flat(params)-flat(after_f))
                mask[j] = method=="Hu" or cu<=cf
                if not mask[j]:
                    restore(params,after_f)
                    opt,twin = twin,opt
                steps.append((h,v,seed,method,ep,j,len(idx),int(mask[j]),ce.item(),cf,cu,nf,nu,
                              logit_dot.item(),dot.item(),pred.item(),cos.item(),ratio.item()))
            if method=="Gate":
                plans.append(mask)
            elif method=="Shuffle":
                for j,idx in enumerate(batches):
                    steps.append((h,v,seed,method,ep,j,len(idx),int(mask[j]),*([np.nan]*10)))
            assert conv[1].num_batches_tracked.item()==conv[4].num_batches_tracked.item()==ep*len(batches)
            if ep in GRID:
                conv.eval()
                with torch.no_grad():
                    training = by_person(forward(x).numpy(),y.numpy(),person[use])
                    val = (np.nan,np.nan)
                    if v>=0:
                        each = fold==v
                        val = by_person(forward(acc[each]).numpy(),labels[each].numpy(),person[each])
                    curves.append((h,v,seed,method,ep,*training,*val))
        if v<0:
            with torch.no_grad():
                predictions.append(forward(test).numpy())
    return steps,curves,predictions


def train(ds,teacher,d,raw):
    start = monotonic()
    dest = OUT/ds/teacher
    dest.mkdir(exist_ok=True,parents=True)
    print(ds,teacher,"targets",flush=True)
    hints,_,_ = prepare(ds,teacher,d,raw,dest)
    folds = range(d.fold.nunique())
    pairs = [(h,(h+1)%len(folds)) for h in folds]
    for pair in pairs:
        held = tuple(sorted(pair))
        fit = d[~d["eval"]&~d.fold.isin(held)]
        hints[held,"Hu"],_ = shared(hints[held],fit)
    args = worker_args(d,raw,{k:t for k,t in hints.items() if isinstance(k[-1],str)})
    outer = [(h,-1,seed) for h in folds for seed in SEEDS]
    inner = [(h,v,seed) for h,v in pairs for seed in SEEDS[::3]]
    jobs = outer+inner
    steps,curves,pred = [],[],{}
    with np.load(PREV/"results"/ds/teacher/"predictions.npz") as prev, \
         ProcessPoolExecutor(7,initializer=init_workers,initargs=args) as pool:
        i = list(prev["arms"]).index("Hu")
        for n,(job,(trace,rows,z)) in enumerate(zip(jobs,pool.map(run_job,jobs),strict=True),1):
            h,v,seed = job
            if v<0:
                key = f"z_{h}_{seed}"
                np.testing.assert_array_equal(z[0],prev[key][i])
                assert np.isfinite(z).all()
                pred[key] = np.stack(z[1:])
            steps.extend(trace)
            curves.extend(rows)
            if n%6==0 or n==len(jobs):
                print(ds,teacher,n,len(jobs),round(monotonic()-start,1),"s",flush=True)
    s = pd.DataFrame(steps,columns=STEP)
    assert np.isfinite(s[s.arm!="Shuffle"].drop(columns="arm")).all().all()
    s.to_csv(dest/"steps.csv.gz",index=False)
    pd.DataFrame(curves,columns=CURVE).to_csv(dest/"fit.csv.gz",index=False)
    np.savez_compressed(dest/"predictions.npz",**pred,arms=METHODS[1:],seeds=SEEDS)
    print(ds,teacher,"matched",len(outer),"Hu runs",flush=True)


if __name__=="__main__":
    for ds in ("USC","MOT"):
        d,x = load_data(ds)
        pd.testing.assert_frame_equal(d,pd.read_csv(FIRST/"results"/ds/"index.csv"))
        for teacher in ("tree","deep"):
            train(ds,teacher,d,x)
