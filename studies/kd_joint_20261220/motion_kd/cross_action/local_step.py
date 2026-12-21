"""Explore one-step effects on the reproduced K trajectories. Only K advances."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
import pandas as pd
import torch

from replay import FIRST, REL, OUT, UP, WALK, ce, pools, recording_pairs, votes
from train_cross import targets
from model import augment, Student


def probes(base, y):
    k, b = base["K"], base["B"]
    down = y == 0
    only = np.where(down[:, None], b, k)
    rest = np.where(down[:, None], k, b)
    pinned = only.copy()
    ratio = k[down, UP].astype(float)/(k[down, UP].astype(float)+k[down, WALK])
    mass = only[down, UP].astype(float)+only[down, WALK]
    pinned[down, UP] = ratio*mass
    pinned[down, WALK] = (1-ratio)*mass
    assert pinned.min()>0
    np.testing.assert_allclose(pinned.sum(1), 1., atol=4e-7, rtol=0)
    np.testing.assert_array_equal(pinned[np.arange(len(y)),y], k[np.arange(len(y)),y])
    np.testing.assert_allclose(pinned[down,UP]/(pinned[down,UP]+pinned[down,WALK]),ratio,atol=2e-7,rtol=0)
    np.testing.assert_allclose(pinned[down,UP]+pinned[down,WALK],mass,atol=1e-7,rtol=0)
    return dict(B=b, down=only, rest=rest, pinned=pinned, K=k)


def audit_pinning(h, train, q):
    y = train.y.to_numpy()
    w = ce.weights(train.person.to_numpy(), y, 6)
    use = (y==0) & (q["down"].argmax(1)==0)
    a, b = q["down"][use], q["pinned"][use]
    assert np.all((a[:,1:]==a[:,1:].max(1,keepdims=True)).sum(1)==1)
    second = a[:,1:].argmax(1)
    errors = [np.abs(np.average(b[second==c]-a[second==c],axis=0,
                               weights=w[use][second==c])).max() for c in np.unique(second)]
    assert max(errors)<1e-7
    return h,len(a),(b.argmax(1)!=0).sum(),(b[:,1:].argmax(1)!=second).sum(),max(errors)


def checkpoints(d, groups, h):
    use = [(p, i, j) for view,p,_,i,j in groups if view=="other" and d.fold.at[i[0]]==h]
    indices = np.unique(np.concatenate([a for _,i,j in use for a in (i,j)]))
    people = sorted(set(p for p,_,_ in use))
    weights = np.zeros((len(people), 2, len(indices)))
    for p, i, j in use:
        weights[people.index(p), 0, np.searchsorted(indices, i)] += 1
        weights[people.index(p), 1, np.searchsorted(indices, j)] += len(i)/len(j)
    weights /= weights.sum(2, keepdims=True)
    assert (d.fold.loc[indices]==h).all()
    return indices, people, weights


def replay_k(job):
    h, seed, steps = job
    acc, labels, person, fold, masks, _ = ce.train.tensors
    use = fold!=h
    x, y = acc[use], labels[use]
    q, (ids, people, readout) = masks[h]
    q = {name:torch.from_numpy(t) for name,t in q.items()}
    test = acc[ids]
    w = torch.from_numpy(ce.weights(person[use], y.numpy(), 6).astype("float32"))
    torch.manual_seed(101*seed+h)
    order = ce.batches(len(x), np.random.default_rng([239,seed,h]))
    net = Student("motion", 6)
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=.003, weight_decay=.01)
    shadow = torch.optim.AdamW(params)
    decay = ce.BUDGET["MOT"][1]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, decay, eta_min=.0003)
    rows = []
    for step in range(1, steps+1):
        net.train()
        ix = torch.from_numpy(next(order))
        opt.zero_grad(set_to_none=True)
        logits = net(augment(x[ix]))
        hard = torch.nn.functional.cross_entropy(logits,y[ix],reduction="none")
        lp = torch.log_softmax(logits/2,1)
        def loss(name):
            value = .5*hard-2*(q[name][ix]*lp).sum(1)
            return (value*w[ix]).sum()/w[ix].sum()
        if step%10:
            loss("K").backward()
            opt.step()
        else:
            grads = {name:torch.autograd.grad(loss(name), params, retain_graph=True)
                     for name in q if name!="K"}
            loss("K").backward()
            grads["K"] = [p.grad for p in params]
            initial = [p.detach().clone() for p in params]
            scores = {}
            net.eval()
            for name, grad in grads.items():
                for p, g in zip(params, grad, strict=True):
                    p.grad = g
                if name != "K":
                    shadow.load_state_dict(deepcopy(opt.state_dict()))
                    shadow.step()
                else:
                    opt.step()
                with torch.no_grad():
                    z = net(test).numpy().astype(float)
                    scores[name] = readout @ (z[:, UP]-z[:, WALK])
                    if name!="K":
                        for p, previous in zip(params, initial, strict=True):
                            p.copy_(previous)
            for name, s in scores.items():
                if name != "K":
                    for person_id, (c, a) in zip(people, s-scores["K"], strict=True):
                        rows.append((h,seed,step,person_id,name,c,a,c-a))
        schedule.step()
    old = torch.load(REL/"K"/f"{steps}_fold{h}_{seed}.pt", weights_only=True, map_location="cpu")
    assert all(torch.equal(t, old["state"][key]) for key,t in net.state_dict().items())
    return rows


def main():
    d, raw = pools.build("MOT",verify=True)
    d["eval"] = False
    _, count, rival = votes(d)
    groups = list(recording_pairs(d, count, rival))
    steps = pd.read_csv(FIRST/"stops.csv",index_col="fold").CE.to_dict()
    masks = {}
    checks = []
    with np.load(FIRST/"targets.npz") as source:
        for h, train_step in steps.items():
            assert train_step<=ce.BUDGET["MOT"][1]
            train = d[d.fold!=h]
            base, _ = targets(train, source[f"E{h}"], h)
            masks[h] = probes(base, train.y.to_numpy()), checkpoints(d, groups, h)
            checks.append(audit_pinning(h,train,masks[h][0]))
    pd.DataFrame(checks,columns="fold correct_down changed_top changed_runner max_mean_diff".split()).to_csv(
        OUT/"pinning.csv",index=False)
    rows = []
    jobs = [(h,seed,n) for h,n in steps.items() for seed in ce.SEEDS]
    with ProcessPoolExecutor(8, initializer=ce.init_workers, initargs=ce.worker_args(d,raw,masks)) as pool:
        for i, part in enumerate(pool.map(replay_k, jobs),1):
            rows.extend(part)
            if i%6==0:
                print("exact K replays", i, flush=True)
    table = pd.DataFrame(rows,columns="fold seed step person probe conflict anchor relative".split())
    assert len(table.drop_duplicates(["fold","seed","step"]))==990
    assert table.person.nunique()==21
    table.to_csv(OUT/"local_steps.csv.gz",index=False)
    g = table.groupby(["person","probe"])[["conflict","anchor","relative"]].mean()
    summary = g.groupby("probe").mean()
    summary["up"] = (g.relative>0).groupby("probe").sum()
    print(summary.to_string())


if __name__ == "__main__":
    main()
