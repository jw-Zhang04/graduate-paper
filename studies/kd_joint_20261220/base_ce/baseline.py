"""Fit hard-label students. Every outer prediction uses a rule selected without that person."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from time import monotonic
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
sys.path.insert(0, str(ROOT / "phase9"))
from replicate import load_utd, inputs, SEEDS, worker_args, init_workers
import train

LIMIT = {"UTD": 120, "USC": 60, "MOT": 60, "PAMAP2": 90, "REALDISP": 120}
ARMS = ("plain", "regular", "motion")
INNER = (9101, 9201)


def data(ds):
    d, x = load_utd() if ds == "UTD" else inputs(ds)
    if ds == "UTD":
        pd.testing.assert_frame_equal(d, pd.read_csv(ROOT/"phase9/results/UTD/index.csv"))
    assert d.groupby("person").fold.nunique().eq(1).all()
    if "trial" in d:
        assert d.groupby(["person", "y", "trial"])["eval"].nunique().eq(1).all()
    assert np.array_equal(sorted(d.y.unique()), np.arange(d.y.nunique()))
    return d, x


def fit(job):
    import torch
    from model import Student, augment
    ds, held, seed, arm, stop, save = job
    acc, y, person, fold, _, test = train.tensors
    use = ~np.isin(fold, held)
    x, labels = acc[use], y[use]
    k = int(labels.max())+1
    assert k == int(y.max())+1 and len(torch.unique(labels)) == k
    assert not np.intersect1d(person[use], person[~use]).size
    tag = 99 if not held else held[0] if len(held)==1 else 10+10*held[0]+held[1]
    torch.manual_seed(101*seed+tag)
    rng = np.random.default_rng([239, seed, tag])
    net = Student(arm, k)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    if arm != "plain":
        # REALDISP reached the initial cap in every fold. Keep its first 60 epochs unchanged.
        decay = 60 if ds == "REALDISP" else LIMIT[ds]
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, decay, eta_min=.0003)
    rows, preds = [], {}
    for epoch in range(1, stop+1):
        net.train()
        for idx in torch.tensor_split(torch.from_numpy(rng.permutation(len(x))), (len(x)+95)//96):
            opt.zero_grad(set_to_none=True)
            z = net(x[idx] if arm == "plain" else augment(x[idx]))
            loss = torch.nn.functional.cross_entropy(z, labels[idx])
            loss.backward()
            opt.step()
        if arm != "plain" and epoch <= decay:
            schedule.step()
        if epoch % 5:
            continue
        net.eval()
        with torch.no_grad():
            if len(held) == 2:
                pred = net(acc[~use]).numpy()
                for h, v in (held, held[::-1]):
                    val = fold == v
                    score = train.by_person(pred[fold[~use]==v], y[val].numpy(), person[val])
                    rows.append((h, v, seed, arm, epoch, *score))
                continue
            if epoch not in save:
                continue
            if save[epoch]:
                state = dict(ds=ds, arm=arm, epoch=epoch, seed=seed, classes=k, state=net.state_dict(),
                             people=sorted(set(person[use].tolist())), held=list(held))
                torch.save(state, OUT/ds/save[epoch])
            if held:
                score = train.by_person(net(x).numpy(), labels.numpy(), person[use])
                rows.append((held[0], seed, arm, epoch, *score))
                preds[epoch] = net(test if len(test) else acc[~use]).numpy()
    return rows, preds


def choose(val, counts):
    # Same validation curves as the journal study, with an extra pooled choice for the refit.
    table = pd.concat([val, val.assign(h=-1)], ignore_index=True)
    weights = table.v.map(counts)
    keys = [table.h, table.arm, table.epoch]
    curve = (table[["val_f1", "val_nll"]].mul(weights, axis=0).groupby(keys).sum()
             .div(weights.groupby(keys).sum(), axis=0)).reset_index()
    best = curve.sort_values(["val_nll", "epoch"]).drop_duplicates(["h", "arm"])
    pick = best.sort_values(["val_f1", "val_nll", "arm"], ascending=[False, True, True])
    return curve, pick.drop_duplicates("h").set_index("h").sort_index(), best[best.arm=="plain"].set_index("h")


def run(ds):
    start = monotonic()
    print(ds, "loading", flush=True)
    d, x = data(ds)
    args = worker_args(d, x, None)
    counts = d[~d["eval"]].groupby("fold").person.nunique()
    folds = counts.index.tolist()
    assert folds == list(range(len(folds)))
    dest = OUT / ds
    dest.mkdir(exist_ok=True, parents=True)
    seeds = SEEDS[:3] if ds == "PAMAP2" else SEEDS
    with ProcessPoolExecutor(8, initializer=init_workers, initargs=args) as pool:
        jobs = [(ds, pair, s, a, LIMIT[ds], None) for pair in combinations(folds, 2)
                for s in INNER for a in ARMS]
        rows = []
        for i, (record, _) in enumerate(pool.map(fit, jobs), 1):
            rows.extend(record)
            if i % 18 == 0 or i == len(jobs):
                print(ds, "inner", i, len(jobs), round(monotonic()-start, 1), flush=True)
        val = pd.DataFrame(rows, columns="h v seed arm epoch val_f1 val_nll".split())
        assert len(val) == 2*len(jobs)*(LIMIT[ds]//5) and val.h.ne(val.v).all()
        assert not val.duplicated(list(val.columns[:5])).any() and np.isfinite(val.val_nll).all()
        if ds == "REALDISP":
            first = pd.read_csv(HERE/"initial_60/inner.csv.gz")
            pd.testing.assert_frame_equal(val[val.epoch<=60].reset_index(drop=True), first, atol=1e-10, rtol=0)
        val.to_csv(dest/"inner.csv.gz", index=False)
        curve, pick, plain = choose(val, counts)
        curve.to_csv(dest/"curves.csv", index=False)
        pick["plain_epoch"] = plain.epoch
        pick.to_csv(dest/"selection.csv")
        print(ds, "choices", pick[["arm", "epoch", "plain_epoch"]].to_dict("index"), flush=True)
        jobs = []
        for h in folds:
            a, e = pick.loc[h, "arm"], int(pick.loc[h, "epoch"])
            for s in seeds:
                keep = {"plain": {30: None, int(plain.loc[h, "epoch"]): None}}
                keep.setdefault(a, {})[e] = f"fold{h}_{s}.pt"
                jobs.extend((ds, (h,), s, arm, max(save), save) for arm, save in keep.items())
        rows, logits = [], {}
        for (_, (h,), s, arm, _, _), (record, pred) in zip(jobs, pool.map(fit, jobs)):
            rows.extend(record)
            for epoch, z in pred.items():
                assert np.isfinite(z).all()
                logits[f"{h}_{s}_{arm}_{epoch}"] = z
        pd.DataFrame(rows, columns="h seed arm epoch train_f1 train_nll".split()).to_csv(dest/"fit.csv", index=False)
        np.savez_compressed(dest/"logits.npz", **logits)
        e = int(pick.loc[-1, "epoch"])
        pool.submit(fit, (ds, (), SEEDS[0], pick.loc[-1, "arm"], e, {e: "full.pt"})).result()
    print(ds, "finished", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or LIMIT:
        run(name)
