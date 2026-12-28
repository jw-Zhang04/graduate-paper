"""Frozen four-library width comparison. Only training subjects enter the targets."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "predictions"
sys.path.insert(0, str(HERE.parent / "assumption_review_20261228"))
from controlled import base, ce, tc, torch, DS, FOLDS, SEEDS, load, rows, controls
from targets import balance_mass, teacher_parts


def labels(t, ids, e, owner):
    fr, w, one, beta = rows(t, ids, e)
    k = e.shape[1]
    budget = .1 * (1 - 1/k)
    mass = controls(e, one, w, beta)[0]["Mass"]
    y = fr.y.to_numpy()
    rho = tc.total(e*(1-one), y, w)
    rho /= rho.sum(1, keepdims=True)
    prior = (1-budget)*one + budget*rho[y]

    fr = fr.assign(person=owner[ids.ravel()])
    g = fr.groupby(["person", "y"]).ngroup().to_numpy()
    size = np.bincount(g, w)
    _, rivals, odds = teacher_parts(e, fr)
    b = .5 * balance_mass(odds, g, w, 2*budget)[:, None]
    raw = (1-b)*one + b*rivals
    # Row scaling embeds the training weights in the existing column projection.
    f = (w/size[g]*np.bincount(g)[g])[:, None]
    fixed = tc.project(raw*f, prior*f, fr) / f
    np.testing.assert_allclose((fixed*(1-one)).sum(1), b[:, 0], atol=1e-10, rtol=0)
    targets = dict(Hard=one, LS10=.9*one+.1/k, Mass=mass, Prior=prior, SFixed=fixed)
    q = {a: v.astype("float32") for a, v in targets.items()}
    for a, v in q.items():
        assert v.min() >= 0 and np.max(abs(v.sum(1, dtype=float)-1)) < 2e-7
        if a != "Hard":
            assert abs(np.average((v*(1-one)).sum(1), weights=w)-budget) < 1e-7
    err = tc.total(q["SFixed"] - q["Prior"], g, w) / size[:, None]
    assert np.max(abs(err)) < 1e-7
    return q


def run(ds):
    d, raw, x, ev, query = load(ds)
    teachers = tc.teachers(d, raw)
    features = ce.train.teacher_features(raw)[:, :32]
    for h in FOLDS:
        keep, held = (d.fold != h).to_numpy(), (ev.fold == h).to_numpy()
        t = d[keep].reset_index(drop=True)
        assert set(t.person).isdisjoint(ev.person[held])
        owner = tc.groups(t, features[keep], DS.index(ds))["Signal"]
        pool = {v: teachers[h, v] for v in FOLDS if v != h}
        train, test = x[keep], query[held].cuda()
        for seed in SEEDS[:2]:
            dest = OUT / f"{ds}_{h}_{seed}.npz"
            if dest.exists():
                continue
            start = perf_counter()
            sched = tc.streams(train, h, seed, 600, t.y.nunique())
            ids = sched[1][0].cpu().numpy()
            e = tc.supervise(t, raw[keep], pool, h, seed, sched)
            targets = labels(t, ids, e, owner)
            result = dict(person=ev.person.to_numpy()[held], y=ev.y.to_numpy()[held])
            for name, width in [("small", .5), ("base", 1), ("wide", 2)]:
                stream = sched if width == 1 else tc.streams(train, h, seed, 600, t.y.nunique(), width=width)
                assert all(torch.equal(stream[1][i], sched[1][i]) for i in (0, 1, 3))
                _, z, _, _ = tc.solve(train, t, test, h, seed, 600, targets, presentations=stream,
                                      criterion=base.soft_ce, width=width)
                result.update({f"{name}_{arm}": v for arm, v in z.items()})
            np.savez_compressed(dest, **result)
            print(dest.stem, "15 fits", round(perf_counter()-start, 1), "s", flush=True)


if __name__ == "__main__":
    base.setup()
    OUT.mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in DS:
            run(ds)
    torch.cuda.synchronize()
