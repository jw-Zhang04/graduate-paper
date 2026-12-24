"""Strict paired folds. Inner fitting reads no outer predictions."""
from itertools import combinations
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
sys.path[:0] = [str(P / "relations"), str(P / "joint/use")]
from screen_pairs import (FOLDS, SEEDS_IN, tables, inputs, ARCHIVE, ROOT, transformed,
                          torch, base, ce, streams, solve, projected, teacher_parts)
from fit_use import rename
from fit_joint import SEEDS
from allocation import appearances

DS = ("KU", "MOT", "WISDM", "AICOS")
ARMS = ("LS10", "C", "P2", "RotP")
STEPS = (300, 450, 600, 1200)


def data(ds):
    if ds == "AICOS":
        d, ev = tables(ds)
        member = (ROOT/"independent_20261222/results/signals.npz").relative_to(ROOT.parents[1])
        raw = subprocess.check_output(["tar.exe", "-xOf", str(ARCHIVE/"independent_20261222.tar.zst"),
                                       member.as_posix()])
        with np.load(BytesIO(raw)) as f:
            x6, acc = f["six"], f["acc"]
        np.testing.assert_array_equal(x6[:,:,:3], acc[ev.paired])
    else:
        d, _, x6, ev, acc, _ = inputs(ds)

    def norm(t, x):
        return torch.from_numpy(ce.worker_args(t.assign(**{"eval": False}), x, {})[0])

    assert d.groupby("person").fold.nunique().eq(1).all()
    pd.testing.assert_series_equal(d.groupby("person").fold.first(), ev.groupby("person").fold.first())
    return d, x6, norm(d, x6), ev, norm(ev, acc)


def forest(t, x):
    clf = ce.train.ExtraTreesClassifier(n_estimators=128, min_samples_leaf=5, criterion="entropy",
                                      max_features="sqrt", class_weight="balanced", random_state=7201)
    return clf.fit(x, t.y.to_numpy())


def supervise(t, raw, models, key, seed, sched):
    ids, six, err = transformed(raw, key, seed, sched)
    x = ce.train.teacher_features(six)
    del six
    e = np.full((len(ids), t.y.nunique()), np.nan, dtype="float32")
    for v, clf in models.items():
        take = t.fold.to_numpy()[ids] == v
        e[take] = ce.train.soften(clf.predict_proba(x[take]).astype("float32"))
    assert np.isfinite(e).all()
    return e


def fit(t, train, test, key, seed, sched, e, n, extended, save):
    init, items, rng = sched
    k = t.y.nunique()
    ids = items[0][:n].cpu().numpy().ravel()
    frame, _, _ = appearances(t, ids)
    w = ce.weights(t.person.values, t.y.values, k)[ids].reshape(n, -1)
    w = (w / w.sum(1, keepdims=True)).ravel()
    p, c, ls, error = projected(teacher_parts(e[:len(ids)], frame), frame, w)
    mapping_seed = SEEDS[SEEDS_IN.index(seed)] if seed in SEEDS_IN else seed
    rot = np.take_along_axis(p, rename(frame, k, mapping_seed, key), axis=1)
    targets = dict(LS10=ls, C=c, P2=p, RotP=rot)
    ix = np.arange(n)
    if extended:
        assert n == 600
        ix = np.r_[ix, np.random.default_rng([20261224, key, seed]).permutation(n)]
    schedule = [z[torch.as_tensor(ix, device="cuda")] for z in items]
    schedule[-1][n:] = .0003
    q = {arm: a.reshape(n, -1, k)[ix].reshape(-1, k).astype("float32") for arm, a in targets.items()}
    obs = {n: lambda arm, net: save(n, arm, base.predict(net, test))} if extended else None
    _, end, _, _ = solve(train, t, test, key, seed, len(ix), q, presentations=(init, schedule, rng),
                          criterion=base.soft_ce, observers=obs)
    for arm, val in end.items():
        save(len(ix), arm, val)
    return np.sqrt(np.average(((p-ls)**2).sum(1), weights=w)), error


def inner(ds):
    tic = perf_counter()
    d, raw, x, ev, test = data(ds)
    old = pd.read_csv(P / "relations/confidence/inner.csv").set_index(["panel","a","b","seed"])
    feats = ce.train.teacher_features(raw)
    teachers = {v: forest(d[d.fold==v], feats[d.fold==v]) for v in FOLDS}
    rows = []
    for a, b in combinations(FOLDS, 2):
        key = 20+10*a+b
        keep = d.fold.isin([a,b]).to_numpy()
        t = d[keep].reset_index(drop=True)
        val = ev[~ev.fold.isin([a,b])].reset_index(drop=True)
        assert set(t.person).isdisjoint(val.person)
        train = x[keep]
        query = test[~ev.fold.isin([a,b]).to_numpy()].cuda()
        k = t.y.nunique()
        for seed in SEEDS_IN:
            sched = streams(train, key, seed, 600, k)
            e = supervise(t, raw[keep], {a:teachers[b], b:teachers[a]}, key, seed, sched)

            def save(n, arm, z):
                pred = z.argmax(1)
                for u, ix in val.groupby("person").indices.items():
                    v = val.fold.iloc[ix[0]]
                    h, = set(FOLDS)-{a,b,v}
                    y = val.y.to_numpy()[ix]
                    cm = np.bincount(k*y+pred[ix], minlength=k*k).reshape(k,k)
                    f = 200*(cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
                    rows.append((ds,h,v,a,b,u,seed,arm,n,f))

            for n in STEPS[:3]:
                rms, error = fit(t, train, query, key, seed, sched, e, n, n==600, save)
                if n == 600:
                    np.testing.assert_allclose(rms, old.loc[(ds,a,b,seed),"rms_to_ls"], atol=1e-9, rtol=0)
            print(ds, a, b, seed, "OK", round(perf_counter()-tic,1), flush=True)
        table = pd.DataFrame(rows,columns="ds h v a b person seed arm steps F1".split())
        table.to_csv(HERE/f"{ds}_validation.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    base.setup()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or DS:
            inner(ds)
    torch.cuda.synchronize()
