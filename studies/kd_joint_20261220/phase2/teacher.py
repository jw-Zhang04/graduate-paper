"""Cross-fitted residual teacher. The extra leave-one-group-out level is for teacher stopping."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "phase1"
sys.path.insert(0, str(FIRST))
from train import GRID, by_person
from inputs import load_data

import numpy as np
import pandas as pd
from scipy.special import softmax


def name(held):
    return "_".join(str(h) for h in held)


def initialize(dev, test, labels, group, person, test_group):
    global cache
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cache = dev, test, labels, group, person, test_group


def fit_teacher(held):
    import torch
    from torch import nn
    from torch.nn.functional import cross_entropy

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.branch = nn.Sequential(nn.Conv1d(24,24,5,padding=2,bias=False), nn.BatchNorm1d(24),
                                        nn.ReLU(), nn.Conv1d(24,24,3,padding=1,bias=False),
                                        nn.BatchNorm1d(24))

        def forward(self, x):
            return torch.relu(x + self.branch(x))

    dev, test, labels, group, person, test_group = cache
    fit = ~np.isin(group, held)
    assert set(person[fit]).isdisjoint(person[~fit])
    k = int(labels[fit].max())+1
    assert set(labels[fit]) == set(range(k))
    scale = np.sqrt((dev[fit,:,3:]**2).mean())

    def tensor(raw):
        x = raw.copy()
        x[:,:,:3] /= np.sqrt((x[:,:,:3]**2).mean((1,2), keepdims=True))
        x[:,:,3:] /= scale
        assert np.isfinite(x).all()
        return torch.from_numpy(x.transpose(0,2,1).copy())

    x, y = tensor(dev[fit]), torch.from_numpy(labels[fit])
    # Only singleton exclusions provide the fixed reference for final recordings.
    if len(held) == 1:
        out = tensor(test[test_group == held[0]])
    else:
        out = tensor(dev[~fit])
    torch.manual_seed(7201)
    trunk = nn.Sequential(nn.Conv1d(6,24,7,2,3,bias=False), nn.BatchNorm1d(24), nn.ReLU(),
                          Residual(), nn.MaxPool1d(2), Residual(), nn.MaxPool1d(2), Residual())
    head = nn.Sequential(nn.Dropout(.2), nn.Linear(48,k))
    opt = torch.optim.AdamW([*trunk.parameters(), *head.parameters()], lr=.002, weight_decay=.01)

    def forward(batch):
        h = trunk(batch)
        return head(torch.cat([h.mean(2), h.amax(2)], dim=1))

    rng = np.random.default_rng(7201)
    checkpoints, validation, training = [], [], []
    for ep in range(1, GRID[-1]+1):
        trunk.train()
        head.train()
        for batch in np.array_split(rng.permutation(len(y)), (len(y)+95)//96):
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(forward(x[batch]), y[batch], label_smoothing=.05)
            loss.backward()
            opt.step()
        if ep not in GRID:
            continue
        trunk.eval()
        head.eval()
        with torch.no_grad():
            tr = by_person(forward(x).numpy(), labels[fit], person[fit])
            pred = forward(out).numpy()
        assert np.isfinite(pred).all()
        training.append((name(held),ep,int(fit.sum()),*tr))
        if len(held) < 4:
            checkpoints.append(pred)
        if len(held) > 1:
            for v in held:
                other = tuple(h for h in held if h != v)
                ids = group == v
                score = by_person(pred[ids[~fit]], labels[ids], person[ids])
                validation.append((name(other),v,ep,*tr,*score))
    return np.asarray(checkpoints), validation, training


def main(ds, workers):
    path = HERE/"results"/ds
    d, x = load_data(ds)
    pd.testing.assert_frame_equal(d, pd.read_csv(FIRST/"results"/ds/"index.csv"))
    crossfit(ds, workers, path, d, x)


def crossfit(ds, workers, path, d, x, *, person_cv=False):
    start = monotonic()
    path.mkdir(exist_ok=True, parents=True)
    dev = ~d["eval"].to_numpy()
    ref_rows = dev if person_cv else ~dev
    fit = d[dev].reset_index(drop=True)
    fold = fit.fold.to_numpy()
    test_fold = d.fold[ref_rows].to_numpy()
    folds = list(range(d.fold.nunique()))
    counts = fit.groupby("fold").person.nunique()
    assert fit.groupby("person").fold.nunique().eq(1).all()
    jobs = [s for size in range(1,5) for s in combinations(folds,size)]
    args = (x[dev], x[ref_rows], fit.y.to_numpy(np.int64), fold, fit.person.to_numpy(), test_fold)
    predictions, validation, training = {}, [], []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=args) as pool:
        for n, (held, (z, v, t)) in enumerate(zip(jobs, pool.map(fit_teacher, jobs), strict=True), 1):
            if len(held) < 4:
                predictions[held] = z
            validation.extend(v)
            training.extend(t)
            if n % 10 == 0 or n == len(jobs):
                print(ds, f"{monotonic()-start:.0f}s teachers {n}/{len(jobs)}", flush=True)
    curves = pd.DataFrame(validation, columns="exclude v epoch train_f1 train_nll val_f1 val_nll".split())
    assert not curves.duplicated(["exclude","v","epoch"]).any()
    assert np.isfinite(curves.iloc[:,3:]).all().all()
    curves.to_csv(path/"teacher_inner.csv.gz",index=False)
    pd.DataFrame(training,columns="exclude epoch n train_f1 train_nll".split()).to_csv(
        path/"teacher_fit.csv",index=False)
    weights = curves.v.map(counts)
    keys = [curves.exclude,curves.epoch]
    loss = ((curves.val_nll*weights).groupby(keys).sum()/weights.groupby(keys).sum()).unstack()
    picks = loss.idxmin(axis=1)
    loss.assign(selected=picks).to_csv(path/"teacher_stops.csv")
    q = {}
    for s,z in predictions.items():
        select = curves.loc[curves.exclude == name(s)]
        assert set(select.v) == set(folds)-set(s) and len(select) == len(GRID)*(len(folds)-len(s))
        q[s] = softmax(z[GRID.index(picks[name(s)])].astype(float)/2, axis=1)
    k = fit.y.nunique()
    reference = np.full((len(test_fold), k), np.nan)
    for h in folds:
        reference[test_fold == h] = q[h,]
    np.testing.assert_allclose(reference.sum(1),1)
    hints = {}
    for exclude in (s for s in predictions if len(s) < 3):
        tr = ~np.isin(fold, exclude)
        e = np.full((tr.sum(), k), np.nan)
        for j in set(folds)-set(exclude):
            s = tuple(sorted(exclude+(j,)))
            e[fold[tr]==j] = q[s][fold[np.isin(fold,s)]==j]
        np.testing.assert_allclose(e.sum(1),1,atol=1e-12)
        hints["e_"+name(exclude)] = e
    np.savez_compressed(path/"teachers.npz",reference=reference,**hints)
    print(ds, "teacher stop counts", picks.value_counts().sort_index().to_dict(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("USC","MOT"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.dataset, args.workers)
