"""Paired WISDM directional intervention. Only this experiment's directory is written."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"selection"))
from run_selection import (OUT, FOLDS, ce, inputs, teacher_dir, verify_ledger, supervision,
                           Student, replay_inputs, route_gradients, loss, logits)
import numpy as np
import pandas as pd
import torch

BASE = OUT/"WISDM"
DEST = HERE/"results"
PATHS = DEST/"paths"
TIMES = (1, 25, *range(50, 601, 50))
SIGNS = ("Plus_G", "Minus_G")
JOBS = [(h,s) for h in FOLDS for s in ce.SEEDS]


def targets(g, saved, h):
    q = supervision(g, saved, (h,))
    center = q["G2"].astype(float)
    d = q["U2"].astype(float)-center
    y = g.y.to_numpy()
    w = ce.weights(g.person.to_numpy(), y, 5)
    w /= w.sum()
    b = np.empty_like(d)
    rows = []
    assert center.min()>0
    for (f,c), group in g.groupby(["fold","y"]):
        i = group.index
        scale = .99/max(1., (d[i]/center[i]).max())
        b[i] = scale*d[i]
        assert abs(w[i]@b[i]/w[i].sum()).max()<1e-7
        rows.append((h,f,c,len(i),scale,w[i]@(d[i]**2).sum(1),w[i]@(b[i]**2).sum(1)))
    plus, minus = [(center+sign*b).astype("float32") for sign in (1,-1)]
    for soft in (plus,minus):
        assert soft.min()>0
        np.testing.assert_allclose(soft.sum(1,dtype=float),1.,atol=2e-7,rtol=0)
        idx = np.arange(len(g)), y
        np.testing.assert_array_equal(soft[idx],center[idx])
        for _, group in g.groupby(["fold","y"]):
            i = group.index
            assert abs(w[i]@(soft[i]-center[i])/w[i].sum()).max()<1e-7
    np.testing.assert_allclose(plus.astype(float)+minus,2*center,atol=7e-8,rtol=0)
    return dict(G2=q["G2"], U2=q["U2"], Plus2=plus, Minus2=minus), rows


def prepare():
    d,x,_,test,a,_ = inputs("WISDM")
    assert (len(d),len(test),d.person.nunique()) == (21357,21407,48)
    verify_ledger(d,teacher_dir("WISDM"))
    meta = {"eval":(test.y.to_numpy(),test.person.to_numpy(),test.fold.to_numpy())}
    rows = []
    with np.load(teacher_dir("WISDM")/"targets.npz") as saved:
        for h in FOLDS:
            g = d[d.fold!=h].reset_index(drop=True)
            meta[h], group = targets(g,saved,h)
            rows.extend(group)
    ledger = pd.DataFrame(rows,columns="h scoring_fold action n scale raw_sq scaled_sq".split())
    assert len(ledger)==60 and abs(np.sqrt(ledger.scaled_sq.sum()/ledger.raw_sq.sum())-.71393249)<1e-6
    args = ce.worker_args(d.assign(**{"eval":False}),x,meta)
    eval_x = ce.worker_args(test.assign(**{"eval":False}),a,{})[0]
    return (*args[:-1],eval_x), ledger


def dataset(h):
    raw,labels,people,fold,meta,test = ce.train.tensors
    ty,tu,tf = meta["eval"]
    train, held = fold!=h, tf==h
    u,y = people[train],labels[train]
    assert len(np.unique(u))==36 and len(np.unique(tu[held]))==12 and set(u).isdisjoint(tu[held])
    w = ce.weights(u,y.numpy(),5)
    q = {a:torch.from_numpy(v) for a,v in meta[h].items()}
    return raw[train], y, u, torch.tensor(w,dtype=torch.float32), q, test[held],ty[held],tu[held]


def check_original(net, h, seed, arm, held):
    folder = (BASE if arm=="G2" else BASE/"route")/f"fold{h}_{seed}"
    prior = torch.load(folder/(arm+".pt"),map_location="cpu",weights_only=True)
    assert prior["step"]==600 and prior["held"]==[h] and prior["seed"]==seed
    assert all(torch.equal(a,prior["state"][k]) for k,a in net.state_dict().items())
    with np.load(folder/"scores.npz") as old:
        np.testing.assert_array_equal(logits(net,held),old[arm])


def run(job):
    h,seed,arms = job
    x,y,_,w,q,held,_,_ = dataset(h)
    batches,views,states = replay_inputs(x,h,seed,600,5)
    assert batches.unique().numel()==len(x)
    record, audit = {}, []
    for arm in arms:
        torch.manual_seed(101*seed+h)
        model = Student("motion",5)
        opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.0003)
        record[arm] = {0:deepcopy(model.state_dict())}
        for j,i in enumerate(batches):
            t = j+1
            probe = arm=="G2" and t in TIMES
            if probe:
                pre = deepcopy(model.state_dict())
                grads = []
            for tag in (*SIGNS,arm) if probe else (arm,):
                # Copy parameters and AdamW moments together. Only the actual arm continues.
                net,stepper = (model,opt) if tag==arm else deepcopy((model,opt))
                stepper.zero_grad(set_to_none=True)
                torch.set_rng_state(states[j])
                z = net(views[j])
                body, head = loss(tag,z,i,y,w,q)
                if head is None:
                    body.backward()
                else:
                    route_gradients(net,body,head,j==0)
                stepper.step()
                if probe:
                    grads.append(torch.cat([p.grad.flatten() for p in net.conv.parameters()]))
                    if tag!=arm:
                        record.setdefault("step_"+tag,{})[t] = net.state_dict()
                        if tag==SIGNS[0]:
                            shared_z = z.detach()
                    assert torch.equal(shared_z,z.detach())
            lr.step()
            if t in TIMES:
                assert torch.isfinite(body) and net.conv[1].num_batches_tracked.item()==t
                record[arm][t] = deepcopy(model.state_dict())
            if probe:
                for tag in SIGNS:
                    state = record["step_"+tag][t]
                    for key,v in model.state_dict().items():
                        if key.startswith("head.") or key.endswith(("running_mean","running_var","num_batches_tracked")):
                            assert torch.equal(v,state[key])
                vp, vm = grads[2]-grads[0], grads[2]-grads[1]
                err = ((vp+vm).norm()/vp.norm()).item()
                assert err<1e-4
                record.setdefault("before",{})[t] = pre
                record.setdefault("batch_v",{})[t] = (vp-vm)/2
                audit.append((h,seed,t,err,vp.norm().item(),vm.norm().item()))
        if arm in ("G2","U_G"):
            check_original(model,h,seed,arm,held)
    if "G2" in arms:
        assert len(audit)==len(TIMES)
        for a in SIGNS:
            assert all(torch.equal(v,record[a][0][k]) for k,v in record["G2"][0].items())
            assert all(torch.equal(v,record[a][1][k]) for k,v in record["step_"+a][1].items())
        torch.save(record,PATHS/f"fold{h}_{seed}.pt")
    return audit


def main():
    start = monotonic()
    args, ledger = prepare()
    print("WISDM inputs and mirror targets checked",flush=True)
    PATHS.mkdir(parents=True,exist_ok=True)
    rows = []
    with ProcessPoolExecutor(6,initializer=ce.init_workers,initargs=args) as pool:
        pool.submit(run,(0,9101,("U_G",))).result()
        print("original U_G routing exactly replayed",flush=True)
        jobs = [(h,s,("G2",*SIGNS)) for h,s in JOBS]
        for j,part in enumerate(pool.map(run,jobs),1):
            rows.extend(part)
            print(j,"/ 24 complete, G2 exact, both signs and local steps",round(monotonic()-start),"s",flush=True)
    ledger.to_csv(DEST/"targets.csv",index=False)
    pd.DataFrame(rows,columns="h seed step symmetry_error norm_plus norm_minus".split()).to_csv(
        DEST/"replay.csv",index=False)


if __name__=="__main__":
    main()
