"""After freezing inner choices, fit only missing outer budgets on the union of chosen steps."""
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path
import sys
import subprocess

import numpy as np
import pandas as pd

from choose import choose
from inner_fit import (DS, SEEDS, FOLDS, ARMS, HERE, P, ROOT, base, torch, ce, forest, data,
                       streams, supervise, fit, ARCHIVE)
from strength.support import archive


def original(ds, h):
    return 600 if ds == "AICOS" else base.steps(ds, h)


def reuse(ds, h, n):
    return n == original(ds,h) or (n == 1200 and original(ds,h) == 600)


def prefix_key(ds,h,n,key):
    # Only LS10 is independent of how many presentations the projection sees.
    pct = 100*n/original(ds,h)
    if key.endswith("_LS10") and pct in (50,75):
        return f"p{int(pct)}_{key}"


def extra_scores(ds,h,n,key,history,extra):
    prefix = prefix_key(ds,h,n,key)
    return history[prefix] if prefix else extra[f"n{n}_{key}"]


def archived(ds, folds):
    keys = {(ds,h,s) for h in folds for s in SEEDS}
    refs = {}
    if ds == "AICOS":
        prefix = (ROOT / "independent_20261222/results/paired").relative_to(ROOT.parents[1])
        with TemporaryDirectory() as temp:
            subprocess.run(["tar.exe","-xf",str(ARCHIVE/"independent_20261222.tar.zst"),
                            "-C",temp,"--strip-components=5",prefix.as_posix()+"/*.npz"],check=True)
            for key in keys:
                _,h,s = key
                with np.load(Path(temp)/f"fold{h}_{s}.npz") as f:
                    refs[key] = f["ids"], f["q_E"]
    else:
        for key, blob in archive("reviewer_views", ".npz", keys):
            with np.load(blob) as f:
                refs[key] = f["ids"], f["q_syncE"]
    assert set(refs) == keys
    return refs


def frozen(ds):
    path = HERE / f"{ds}_chosen.csv"
    table = pd.read_csv(path)
    pd.testing.assert_frame_equal(table, choose(ds)[0], atol=1e-9, rtol=0)
    return table.pivot(index="h",columns="arm",values="steps")


def run(ds):
    start = perf_counter()
    plan = frozen(ds)
    missing = {h: sorted(n for n in set(plan.loc[h]) if not reuse(ds,h,n)) for h in FOLDS}
    print(ds, "missing", missing, flush=True)
    if not any(missing.values()):
        return
    refs = archived(ds, [h for h in FOLDS if missing[h]])
    d, raw, x, ev, query = data(ds)
    out = {}
    for h, needed in missing.items():
        if not needed:
            continue
        keep = (d.fold!=h).to_numpy()
        t = d[keep].reset_index(drop=True)
        train, test = x[keep], query[(ev.fold==h).to_numpy()].cuda()
        count = len(test)
        if ds == "AICOS":
            # Preserve the final inference batch shape used by base.aicos and its archived logits.
            test = torch.cat((test, train.cuda()))
        assert set(t.person).isdisjoint(ev.person[ev.fold==h])
        models = {}
        if max(min(n,600) for n in needed) > original(ds,h):
            feats = ce.train.teacher_features(raw[keep])
            for v in sorted(set(t.fold)):
                ix = t.fold!=v
                assert set(t.person[ix]).isdisjoint(t.person[~ix])
                models[v] = forest(t[ix], feats[ix])
        for seed in SEEDS:
            sched = streams(train, h, seed, 600, t.y.nunique())
            ids, e = refs.pop((ds,h,seed))
            np.testing.assert_array_equal(sched[1][0].cpu().numpy().ravel()[:len(ids)], ids)
            if models:
                full = supervise(t,raw[keep],models,h,seed,sched)
                np.testing.assert_array_equal(full[:len(ids)],e)
                e = full

            def save(n,arm,z):
                if n in needed:
                    out[f"n{n}_fold{h}_{seed}_{arm}"] = z[:count].copy()

            for n in sorted({min(600,n) for n in needed}):
                fit(t,train,test,h,seed,sched,e,n,n==600 and 1200 in needed,save)
            print(ds,h,seed,"OK",round(perf_counter()-start,1), flush=True)
    assert not refs and len(out) == sum(map(len,missing.values()))*len(SEEDS)*len(ARMS)
    with np.load(HERE.parent / f"{ds}.npz") as history:
        for name in list(out):
            steps,key = name.split("_",1)
            prefix = prefix_key(ds,int(key[4]),int(steps[1:]),key)
            if prefix:
                np.testing.assert_array_equal(out.pop(name),history[prefix])
    np.savez_compressed(HERE / f"{ds}_extra.npz", **out)


if __name__ == "__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or DS:
            run(ds)
    torch.cuda.synchronize()
