"""Nested subject selection. Run all inner fits before scoring any outer tests."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import os
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from cohorts import OUT, DS, FOLDS, SEEDS, ce, inputs, steps, teacher_dir, verify_ledger
from menu import INNER, FIXED, ROUTES, select, supervision
from train_width import Student, replay_inputs, route_gradients

SCORE = "h v person seed arm step n F1 NLL acc".split()


def scores(z, y, u):
    k = z.shape[1]
    pred = z.argmax(1)
    nll = np.logaddexp.reduce(z.astype(float), axis=1)-z[np.arange(len(y)),y]
    for p in np.unique(u):
        ix = u == p
        cm = np.bincount(k*y[ix]+pred[ix], minlength=k*k).reshape(k,k)
        assert cm.sum(1).min() > 0
        f1 = 200*(cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
        yield p, ix.sum(), f1, nll[ix].mean(), 100*(pred[ix]==y[ix]).mean()


@torch.inference_mode()
def logits(net, x):
    net.eval()
    z = torch.cat([net(batch) for batch in x.split(512)]).numpy()
    assert np.isfinite(z).all()
    net.train()
    return z


def loss(tag, z, i, y, w, q):
    smoothing = float(tag[2:])/100 if tag.startswith("LS") else 0.
    hard = F.cross_entropy(z, y[i], reduction="none", label_smoothing=smoothing)
    if tag == "CE" or smoothing:
        return (w[i]*hard).sum()/w[i].sum(), None
    body, head = (a+"2" for a in tag.split("_")) if "_" in tag else (tag, tag)
    t = int(body[-1])
    alpha = .25 if t==1 else .50
    log_s = torch.log_softmax(z/t, 1)

    def total(arm):
        value = (1-alpha)*hard - t*t*alpha*(q[arm][i]*log_s).sum(1)
        return (w[i]*value).sum()/w[i].sum()
    return total(body), total(head) if body!=head else None


def fit(job):
    ds, held, seed, arms = job
    raw, labels, people, fold, meta, test = ce.train.tensors
    eval_y, eval_u, eval_fold = meta["eval"]
    mask = ~np.isin(fold, held)
    x, y, u = raw[mask], labels[mask], people[mask]
    assert set(u).isdisjoint(eval_u[np.isin(eval_fold, held)])
    k = int(y.max())+1
    w = torch.from_numpy(ce.weights(u, y.numpy(), k).astype("float32"))
    q = {a: torch.from_numpy(v) for a,v in meta[held].items()}
    assert all(v.shape == (len(y),k) for v in q.values())
    outer = len(held)==1
    tag = held[0] if outer else 10+10*held[0]+held[1]
    pairs = [(held[0], held[0])] if outer else [held, held[::-1]]
    readouts = [(h, v, steps(ds,h), eval_fold==v) for h,v in pairs]
    if meta["curve"]:
        # KU has the same window index for training and evaluation. Keep validation batches intact.
        readouts = [(h,v,t,ix) for h,v in pairs for t in (300,600) for ix in (eval_fold==v,mask)]
    stop = max(item[2] for item in readouts)
    batches, views, states = replay_inputs(x,tag,seed,stop,k)
    assert batches[:min(t for _,_,t,_ in readouts)].unique().numel() == len(y)
    path = meta["output"]/f"fold{held[0]}_{seed}"
    if outer:
        path.mkdir(exist_ok=True)
    rows, predictions, timings = [], {}, []
    for a in arms:
        start = perf_counter()
        torch.manual_seed(101*seed+tag)
        net = Student("motion", k)
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.0003)
        for j,ids in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            torch.set_rng_state(states[j])
            z = net(views[j])
            body, head = loss(a, z, ids, y, w, q)
            if head is not None:
                route_gradients(net, body, head, j==0)
            else:
                body.backward()
            opt.step()
            lr.step()
            for h,v,t,ix in readouts:
                if j+1 != t:
                    continue
                assert torch.isfinite(body)
                pred = logits(net, test[ix])
                for p,n,f,nll,acc in scores(pred,eval_y[ix],eval_u[ix]):
                    rows.append((h,v,p,seed,a,t,n,f,nll,acc))
                if outer:
                    predictions[a] = pred
        timings.append(("".join(map(str,held)), seed, a, stop, perf_counter()-start))
        if outer:
            train_z = logits(net, x)
            for p,n,f,nll,acc in scores(train_z,y.numpy(),u):
                rows.append((held[0],-1,p,seed,a,stop,n,f,nll,acc))
            torch.save(dict(ds=ds, arm="motion", classes=k, width=1, step=stop, seed=seed, held=list(held),
                            condition=a, people=np.unique(u).tolist(), n=len(u), state=net.state_dict()), path/(a+".pt"))
        if len(timings)%10==0:
            print(ds, held, seed, len(timings), "/", len(arms), "fits", flush=True)
    if outer:
        np.savez_compressed(path/"scores.npz", **predictions)
    print(ds, held, seed, "complete", len(arms), "fits", flush=True)
    return rows, timings


def run(ds, stage):
    dest = OUT/ds
    inner = stage in ("inner","curve")
    if stage=="route":
        assert (dest/"outer.csv.gz").is_file()
        dest = dest/"route"
        dest.mkdir(exist_ok=True)
    elif stage!="inner":
        choices = pd.read_csv(dest/"choices.csv")
        assert set(choices.h) == set(FOLDS)
    d, x, _, test, a, _ = inputs(ds)
    if stage=="curve":
        assert ds=="KU"
        pd.testing.assert_frame_equal(d,test)
        np.testing.assert_array_equal(x,a)
        picks = choices[choices.policy.isin(["baseline","teacher"])][["h","arm","policy"]]
        picks = pd.concat([picks, pd.DataFrame(dict(h=FOLDS,arm="CE",policy="CE"))])
    verify_ledger(d, teacher_dir(ds))
    splits = list(combinations(FOLDS, 2 if inner else 1))
    jobs = []
    meta = {"eval": (test.y.to_numpy(),test.person.to_numpy(),test.fold.to_numpy()), "output":dest,
            "curve":stage=="curve"}
    start = perf_counter()
    with np.load(teacher_dir(ds)/"targets.npz") as saved:
        for held in splits:
            train = d[~d.fold.isin(held)].reset_index(drop=True)
            meta[held] = supervision(train, saved, held)
            arms = INNER if inner else ROUTES
            if stage=="outer":
                arms = tuple(dict.fromkeys(FIXED + choices.loc[choices.h==held[0],"arm"].tolist()))
            elif stage=="curve":
                arms = tuple(picks.loc[picks.h.isin(held),"arm"].unique())
            jobs.extend((ds,held,seed,arms) for seed in (SEEDS if inner else ce.SEEDS))
    projection = perf_counter()-start
    args = ce.worker_args(d.assign(**{"eval":False}), x, meta)
    test_x = ce.worker_args(test.assign(**{"eval":False}), a, {})[0]
    workers = 9 if inner else 8
    print(ds, stage, "verified inputs", sum(len(j[-1]) for j in jobs), "fits", flush=True)
    with ProcessPoolExecutor(workers, initializer=ce.init_workers, initargs=(*args[:-1],test_x)) as proc:
        tables, times = zip(*proc.map(fit,jobs))
    rows = pd.DataFrame(sum(tables,[]),columns=SCORE)
    assert np.isfinite(rows[["F1","NLL","acc"]]).all().all()
    assert not rows.duplicated(SCORE[:6]).any()
    budget = pd.DataFrame(sum(times,[]),columns="held seed arm steps seconds".split())
    if stage=="curve":
        user_fold = rows.person.map(d.groupby("person").fold.first())
        assert (user_fold!=rows.h).all()
        rows["subset"] = np.where(user_fold==rows.v,"valid","train")
        original = pd.read_csv(dest/"inner.csv.gz").set_index(SCORE[:6])
        replay = rows[(rows.step==600)&(rows.subset=="valid")].set_index(SCORE[:6])
        np.testing.assert_allclose(replay[SCORE[6:]],original.loc[replay.index,SCORE[6:]],rtol=0,atol=1e-10)
        rows = rows.merge(picks,on=["h","arm"])
        print(rows.groupby(["policy","subset","step"])[["F1","NLL"]].mean().round(4))
    rows.to_csv(dest/(stage+".csv.gz"), index=False)
    budget.to_csv(dest/(stage+"_cost.csv"), index=False)
    if stage=="inner":
        selected = select(ds, rows, test)
        selected.to_csv(dest/"choices.csv", index=False)
        print(selected.to_string(index=False))
    print(ds,stage,len(budget),"fits", round(projection,2),"s targets",
          round(perf_counter()-start,1),"s total",flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    assert stage in ("inner","outer","route","curve")
    if stage=="outer":
        assert all((OUT/ds/"choices.csv").is_file() for ds in DS)
    for ds in (sys.argv[2:] or DS):
        assert ds in DS
        run(ds,stage)
