"""Fit a P2 readout on the exact LS10 trajectory, with strictly nested validation."""
from pathlib import Path
from itertools import combinations
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / "paths"))
from fit_paths import (
    torch,
    base,
    streams,
    ce,
    appearances,
    solve,
    predict,
    projected,
    teacher_parts,
    replay,
    transformed,
    data,
    batches,
    SEEDS,
    P,
)
from screen_pairs import load, FOLDS, SEEDS_IN, N
from panel_records import save_panel

PANELS = ("KU", "MOT", "WISDM", "AICOS")


def pair(t, x, test, key, seed, sched, e, verify, held=None):
    k = t.y.nunique()
    ids = sched[1][0].cpu().numpy().ravel()
    n = len(sched[1][0])
    frame, g, _ = appearances(t, ids)
    w = ce.weights(t.person.values, t.y.values, k)[ids].reshape(n, -1)
    w = (w / w.sum(1, keepdims=True)).ravel()
    p, _, ls, err = projected(teacher_parts(e, frame), frame, w)
    q = {"L": ls.astype("float32"), "P": p.astype("float32")}
    inputs, mid, heads = {}, {}, {}
    states, ref, _, check = solve(
        x,
        t,
        test,
        key,
        seed,
        n,
        {"L": q["L"]},
        verify,
        presentations=sched,
        criterion=base.soft_ce,
        head_inputs=inputs,
        midpoint=mid,
    )
    net = base.Student("motion", k).cuda()
    net.load_state_dict(states["L"])
    net.head = torch.nn.Identity()
    features = predict(net, test)
    z = replay(sched, t, q, inputs, states, {"L": torch.from_numpy(features).cuda()}, heads=heads)
    np.testing.assert_array_equal(z["L_L"], ref["L"])
    log = dict(
        steps=n,
        p2_mean_error=err,
        p2_min_y=p[np.arange(len(frame)), frame.y.values].min(),
        rms_to_ls=np.sqrt(np.average(((p - ls) ** 2).sum(1), weights=w)),
        eager=check.get("matches_eager", False),
    )
    if held is not None:
        log.update(base.monitor(t, held, x, test, mid["L"], states["L"]))
    return z["L_L"], z["L_P"], heads, features, log


def inner(ds):
    tic = perf_counter()
    d, x, raw = load(ds)
    k = d.y.nunique()
    X = ce.train.teacher_features(raw)
    teachers = {}
    for v in FOLDS:
        ix = d.fold == v
        clf = ce.train.ExtraTreesClassifier(
            n_estimators=128,
            min_samples_leaf=5,
            criterion="entropy",
            max_features="sqrt",
            class_weight="balanced",
            random_state=7201,
        )
        teachers[v] = clf.fit(X[ix], d.y.to_numpy()[ix])
        np.testing.assert_array_equal(clf.classes_, np.arange(k))
    out, logs = {}, []
    for a, b in combinations(FOLDS, 2):
        tr = d.fold.isin([a, b]).to_numpy()
        t = d[tr].reset_index(drop=True)
        val = d[~tr].reset_index(drop=True)
        assert set(t.person).isdisjoint(val.person)
        key = 20 + 10 * a + b
        train = x[tr]
        for seed in SEEDS_IN:
            sched = streams(train, key, seed, N, k)
            ids, six, alignment = transformed(raw[tr], key, seed, sched)
            folds = t.fold.to_numpy()[ids]
            feats = ce.train.teacher_features(six)
            del six
            e = np.full((len(ids), k), np.nan, dtype="float32")
            for scored, fit in ((a, b), (b, a)):
                ix = folds == scored
                e[ix] = ce.train.soften(teachers[fit].predict_proba(feats[ix]).astype("float32"))
            z, f, _, _, log = pair(
                t, train, x[~tr].cuda(), key, seed, sched, e, key == 21 and seed == SEEDS_IN[0]
            )
            for v, idx in val.groupby("fold").indices.items():
                (h,) = set(FOLDS) - {a, b, v}
                assert h not in set(t.fold) and h != v
                # Data from v are only eligible for choosing coefficients for the excluded h.
                out[f"h{h}_v{v}_{seed}"] = np.stack([z[idx], f[idx]])
            logs.append(dict(panel=ds, a=a, b=b, seed=seed, alignment=alignment, **log))
        print(ds, a, b, round(perf_counter() - tic, 1), flush=True)
    assert len(out) == 24 and sum(row["eager"] for row in logs) == 1
    np.savez_compressed(HERE / f"{ds}_inner.npz", **out)
    save_panel(HERE / "inner.csv", pd.DataFrame(logs))


if __name__ == "__main__":
    base.setup()
    print(torch.__version__, torch.cuda.get_device_name())
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or PANELS:
            assert ds in PANELS
            inner(ds)
    torch.cuda.synchronize()
