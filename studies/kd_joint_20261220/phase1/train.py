"""Nested person-held-out training for the paired recording experiment, CPU only."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from time import monotonic

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from inputs import HERE, load_data, teacher_features

ARMS = ("CE", "D", "H", "E", "SU")
SEEDS = (9101, 9102, 9103, 9201, 9202, 9203)
GRID = (5, 10, 15, 20, 25, 30)


def teachers(d, features, *, person_cv=False):
    """One teacher per exclusion set. No final evaluation recording enters any fit."""
    dev = ~d["eval"].to_numpy()
    ref_rows = dev if person_cv else ~dev
    y, fold = d.y.to_numpy(), d.fold.to_numpy()
    folds = sorted(d.fold.unique())
    k = d.y.nunique()
    reference = np.full((len(d), k), np.nan, dtype="float32")
    targets = {}
    for size in (1, 2):
        for held in combinations(folds, size):
            targets[held] = np.full((len(d), k), np.nan, dtype="float32")
    ledger = []
    for size in (1, 2, 3):
        for excl in combinations(folds, size):
            fit = dev & ~np.isin(fold, excl)
            assert set(d.person[fit]).isdisjoint(d.person[np.isin(fold, excl)])
            clf = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=5, criterion="entropy",
                                       max_features="sqrt", class_weight="balanced", random_state=7201)
            clf.fit(features[fit], y[fit])
            np.testing.assert_array_equal(clf.classes_, np.arange(k))
            for j in excl:
                held = tuple(h for h in excl if h != j)
                use = (fold == j) & (dev if held else ref_rows)
                out = targets[held] if held else reference
                assert np.isnan(out[use]).all()
                out[use] = clf.predict_proba(features[use])
                ledger.append((",".join(map(str, held)), j, int(fit.sum()), int(use.sum())))
    for held, values in targets.items():
        keep = dev & ~np.isin(fold, held)
        assert np.isnan(values[~keep]).all()
        np.testing.assert_allclose(values[keep].sum(1), 1, atol=1e-6)
        targets[held] = soften(values[keep])
    np.testing.assert_allclose(reference[ref_rows].sum(1), 1, atol=1e-6)
    return targets, soften(reference[ref_rows]), ledger


def soften(q):
    p = np.sqrt(q.astype(float).clip(1e-9))
    return p / p.sum(1, keepdims=True)


def make_targets(y, person, e, rng):
    idx = np.arange(len(y))
    d = np.stack([e[y == c].mean(0) for c in range(e.shape[1])])[y]
    p = e[idx, y]
    h = d * ((1 - p) / (1 - d[idx, y]))[:, None]
    h[idx, y] = p
    source = np.empty_like(idx)
    for u in np.unique(person):
        for c in np.unique(y[person == u]):
            group = rng.permutation(idx[(person == u) & (y == c)])
            source[group] = np.roll(group, 1)
    assert (source != idx).all() and (person[source] == person).all() and (y[source] == y).all()
    np.testing.assert_array_equal(np.sort(source), idx)
    result = {"D": d, "H": h, "E": e, "SU": e[source]}
    for q in result.values():
        assert q.min() >= 0 and np.allclose(q.sum(1), 1)
        for c in np.unique(y):
            np.testing.assert_allclose(q[y == c].mean(0), d[y == c][0], rtol=0, atol=1e-12)
    return result, source


def by_person(logits, y, person):
    k = logits.shape[1]
    _, u = np.unique(person, return_inverse=True)
    bins = u*k*k + y*k + logits.argmax(1)
    cm = np.bincount(bins, minlength=(u.max()+1)*k*k).reshape(-1, k, k)
    f1 = 200 * np.diagonal(cm, axis1=1, axis2=2) / np.maximum(1, cm.sum(1)+cm.sum(2))
    nll = np.logaddexp.reduce(logits.astype(float), axis=1)-logits[np.arange(len(y)), y]
    return f1.mean(), (np.bincount(u, nll) / np.bincount(u)).mean()


def init_workers(acc, y, person, fold, hints, test):
    global tensors
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tensors = torch.from_numpy(acc), torch.from_numpy(y), person, fold, hints, torch.from_numpy(test)


def run(job, arms=ARMS, *, student=None, grid=GRID):
    import torch
    from torch import nn
    from torch.nn.functional import cross_entropy, log_softmax
    held, seed, pick = job
    acc, labels, person, fold, hints, test = tensors
    fit = ~np.isin(fold, held)
    x, y = acc[fit], labels[fit]
    if hints is None and arms == ("CE",):
        # Cross-fitted hard-label students do not receive teacher probabilities.
        k, targets, source = int(y.max()) + 1, {}, None
        tag = sum(1 << h for h in held)
    else:
        tag = held[0] if len(held) == 1 else 10 + 10*held[0] + held[1]
        k = hints[held].shape[1]
        targets, source = make_targets(y.numpy(), person[fit], hints[held],
                                       np.random.default_rng([184, tag, seed]))
        for arm in ("Rb", "Hu", "Hf", "P", "Q", "M", "R", "Pm", "Rm"):
            if arm in arms:
                targets[arm] = hints[held,arm]
    rng = np.random.default_rng([239, seed, tag])
    orders = [torch.tensor_split(torch.from_numpy(rng.permutation(len(y))), (len(y)+95)//96)
              for _ in range(grid[-1])]
    train_args = y.numpy(), person[fit]
    valid = ~fit
    if pick is not None and len(test)==0:
        test = acc[valid]  # Whole-person CV with no separate trial pool.
    groups = [(v, fold[valid] == v) for v in held]
    rows, predictions = [], []
    for arm in arms:
        torch.manual_seed(seed*101 + tag)
        if student is None:
            conv = nn.Sequential(nn.Conv1d(3, 12, 7, 2, 3, bias=False), nn.BatchNorm1d(12), nn.ReLU(),
                                 nn.Conv1d(12, 24, 5, 2, 2, bias=False), nn.BatchNorm1d(24), nn.ReLU())
            head = nn.Linear(48, k)
        else:
            conv, head = student(k)
        opt = torch.optim.AdamW([*conv.parameters(), *head.parameters()], lr=.003, weight_decay=.01)
        smoothing = float(arm[2:]) if arm.startswith("LS") else 0.
        target = None if arm == "CE" or smoothing else torch.tensor(targets[arm], dtype=torch.float32)
        chosen = pick[arm] if isinstance(pick,dict) else pick

        def forward(data):
            a = conv(data)
            return head(torch.cat([a.mean(2), a.amax(2)], dim=1))

        saved = {}
        for epoch, batches in enumerate(orders, 1):
            conv.train()
            for idx in batches:
                opt.zero_grad(set_to_none=True)
                logits = forward(x[idx])
                loss = cross_entropy(logits, y[idx],label_smoothing=smoothing)
                if target is not None:
                    loss = .5*loss - 2*(target[idx]*log_softmax(logits/2, 1)).sum(1).mean()
                loss.backward()
                opt.step()
            if epoch not in grid:
                continue
            conv.eval()
            with torch.no_grad():
                train = by_person(forward(x).numpy(), *train_args)
                if pick is None:
                    pred = forward(acc[valid]).numpy()
                    for v, where in groups:
                        h = held[1] if v == held[0] else held[0]
                        score = by_person(pred[where], labels[valid].numpy()[where], person[valid][where])
                        rows.append((h, v, seed, arm, epoch, *train, *score))
                else:
                    rows.append((held[0], seed, arm, epoch, *train))
                    if epoch in (chosen, grid[-1]):
                        saved[epoch] = forward(test).numpy()
        if pick is not None:
            predictions.append([saved[chosen], saved[grid[-1]]])
    return rows, predictions, source


def worker_args(d, raw, hints):
    dev = ~d["eval"].to_numpy()
    fit = d.loc[dev]
    a = raw[:, :, :3]
    a = (a/np.sqrt((a*a).mean((1, 2), keepdims=True))).transpose(0, 2, 1).copy()
    assert np.isfinite(a).all()
    return (a[dev], fit.y.to_numpy(dtype=np.int64), fit.person.to_numpy(),
            fit.fold.to_numpy(), hints, a[~dev])


def main(ds, workers):
    start = monotonic()
    dest = HERE / "results" / ds
    dest.mkdir(exist_ok=True, parents=True)

    def log(*items):
        print(ds, f"{monotonic()-start:.1f}s", *items, flush=True)

    d, raw = load_data(ds)
    dev = ~d["eval"].to_numpy()
    fit = d.loc[dev].reset_index(drop=True)
    folds = sorted(fit.fold.unique())
    assert set(folds) == set(range(len(folds))) and fit.groupby("fold").person.nunique().nunique() == 1
    log("windows", dev.sum(), (~dev).sum())
    hints, reference, ledger = teachers(d, teacher_features(raw))
    pd.DataFrame(ledger, columns="student_exclusions scored_fold fit_windows scored_windows".split()
                 ).to_csv(dest/"teachers.csv", index=False)
    d.to_csv(dest/"index.csv", index=False)
    log("teacher scores ready")
    args = worker_args(d, raw, hints)
    with ProcessPoolExecutor(workers, initializer=init_workers, initargs=args) as pool:
        inner = [(held, seed, None) for held in combinations(folds, 2) for seed in SEEDS]
        rows = []
        for n, (batch, _, _) in enumerate(pool.map(run, inner), 1):
            rows.extend(batch)
            if n % 6 == 0:
                log("validation", n, "/", len(inner))
        columns = "h v seed arm epoch train_f1 train_nll val_f1 val_nll".split()
        val = pd.DataFrame(rows, columns=columns)
        assert np.isfinite(val.iloc[:, 5:]).all().all()
        assert len(val) == len(inner)*2*len(ARMS)*len(GRID) and (val.h != val.v).all()
        assert not val.duplicated(columns[:5]).any()
        val.to_csv(dest/"inner.csv.gz", index=False)
        path = val.groupby(["h", "epoch"]).val_nll.mean().unstack()
        pick = path.idxmin(axis=1)
        path.assign(selected=pick).to_csv(dest/"selection.csv")
        log("epochs chosen without test scores", pick.to_dict())

        outer = [((h,), s, int(pick[h])) for h in folds for s in SEEDS]
        rows, predictions, donors = [], [], {}
        for n, (batch, pred, source) in enumerate(pool.map(run, outer), 1):
            rows.extend(batch)
            predictions.append(pred)
            (h,), s, _ = outer[n-1]
            donors[f"su_{h}_{s}"] = source
            if n % 6 == 0:
                log("refit", n, "/", len(outer))
    training = pd.DataFrame(rows, columns="h seed arm epoch train_f1 train_nll".split())
    assert np.isfinite(training[["train_f1", "train_nll"]]).all().all()
    training.to_csv(dest/"fit.csv.gz", index=False)
    logits = np.asarray(predictions).reshape(len(folds),len(SEEDS),len(ARMS),2,(~dev).sum(),-1)
    assert np.isfinite(logits).all() and logits.shape[-1] == d.y.nunique()
    np.savez_compressed(dest/"predictions.npz", logits=logits, reference=reference,
                        arms=ARMS, seeds=SEEDS, epochs=pick.to_numpy(), endpoints=["selected","30"])
    np.savez_compressed(dest/"targets.npz", **donors, **{f"e_{h}": hints[h,] for h in folds})
    log("finished", logits.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["USC", "MOT"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(args.dataset, args.workers)
