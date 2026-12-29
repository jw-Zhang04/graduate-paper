"""Stage 2A. Choose tree fitting views solely within the development pool of each outer fold."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs"
sys.path.insert(0, str(HERE.parent / "assumption_review_20261228"))
from controlled import ce, forest, load, torch, transformed
from run_selection import replay_inputs, Student

DATA = ("AICOS", "KU", "MOT", "WISDM")
FOLDS = (0, 1, 2, 3)
INNER = (24101, 24102, 24103)


def partition(ds, t):
    folds = sorted(map(int, t.fold.unique()))
    rng = np.random.default_rng([20261229, DATA.index(ds), *folds])
    people = rng.permutation(np.unique(t.person))
    lookup = {p: i for i, g in enumerate(np.array_split(people, 4)) for p in g}
    sub = t.person.map(lookup).to_numpy()
    assert min(np.bincount(sub)) and min(t.assign(sub=sub).groupby("sub").person.nunique()) >= 2
    assert t.assign(sub=sub).groupby(["sub", "person"]).y.nunique().eq(t.y.nunique()).all()
    return sub


def view(raw, x, k, key, seed):
    # Reconstruct a paired view and use the first appearance of each original window.
    b, v, _ = replay_inputs(x, key, seed, (len(x)+95)//96, k)
    ids, wave, _ = transformed(raw, key, seed, (Student("motion", k), (b, v, None, None), None))
    idx, first = np.unique(ids, return_index=True)
    np.testing.assert_array_equal(idx, np.arange(len(x)))
    return ce.train.teacher_features(wave[first])


def fit_tree(t, sub, raw_features, extra, j, axes):
    fit = sub != j
    assert set(t.person[fit]).isdisjoint(t.person[~fit])
    train = t[fit]
    feats = raw_features[fit, :axes]
    if extra is not None:
        train = pd.concat([train, train], ignore_index=True)
        feats = np.concatenate((feats, extra[fit, :axes]))
    return forest(train, feats)


def score(t, sub, feats, extra, tests, j, axes, plus):
    clf = fit_tree(t, sub, feats, extra if plus else None, j, axes)
    held = t[sub == j].reset_index(drop=True)
    y = held.y.to_numpy()
    k = t.y.nunique()
    np.testing.assert_array_equal(clf.classes_, np.arange(k))
    rows = []
    for seed, x in tests.items():
        p = clf.predict_proba(x[sub == j, :axes])
        q = ce.train.soften(p)
        for person, ix in held.groupby("person").indices.items():
            labels = y[ix]
            m = np.bincount(k*labels+p[ix].argmax(1), minlength=k*k).reshape(k,k)
            rows.append(dict(sub=j, axes=3 if axes==32 else 6, plus=int(plus), seed=seed,
                             person=person, windows=len(ix),
                             F1=(200*m.diagonal()/(m.sum(0)+m.sum(1))).mean(),
                             NLL=-np.log(np.maximum(p[ix, labels],1e-9)).mean(),
                             soft_NLL=-np.log(q[ix, labels]).mean(),
                             Brier=np.square(p[ix]-np.eye(k)[labels]).sum(1).mean()))
    return rows


def measure(ds, pool):
    d, raw, x, _, _ = load(ds)
    feats = ce.train.teacher_features(raw)
    for a,b in combinations(FOLDS,2):
        path = RUN / f"trees_{ds}_{a}{b}.csv"
        if path.exists():
            continue
        keep = d.fold.isin([a,b]).to_numpy()
        t = d[keep].reset_index(drop=True)
        sub = partition(ds,t)
        args = raw[keep], x[keep], t.y.nunique(), 20+10*a+b
        extra = view(*args, 24800)
        tests = {0:feats[keep], **{s:view(*args,s) for s in INNER}}
        jobs = [pool.submit(score,t,sub,tests[0],extra,tests,j,axes,plus)
                for j in FOLDS for axes in (32,64) for plus in (False,True)]
        table = pd.DataFrame([row for task in jobs for row in task.result()])
        table = table.assign(ds=ds, a=a, b=b, person_fold=table.person.map(t.groupby("person").fold.first()))
        assert len(table)==16*t.person.nunique() and not table.isna().any().any()
        table.to_csv(path.with_suffix(".tmp"),index=False)
        path.with_suffix(".tmp").replace(path)
        print(ds,a,b,"16 teachers", flush=True)


def summarize():
    frames = []
    for ds in DATA:
        for a,b in combinations(FOLDS,2):
            f = pd.read_csv(RUN/f"trees_{ds}_{a}{b}.csv")
            assert f.ds.eq(ds).all() and f.a.eq(a).all() and f.b.eq(b).all()
            assert set(f.person_fold)=={a,b} and set(f.seed)=={0,*INNER}
            assert not f.duplicated(["axes","plus","person","seed"]).any()
            frames.append(f)
    x = pd.concat(frames)
    stats = ["F1","NLL","soft_NLL","Brier"]
    assert np.isfinite(x[stats]).all().all()
    assert x.groupby(["ds","person","axes","plus","seed"]).size().eq(3).all()
    assert len(x)==112*3*16
    key = ["ds","axes","plus","view"]
    x["view"] = np.where(x.seed==0,"raw","aug")
    report = x.groupby(key+["person"])[stats].mean().groupby(key).mean()
    report.to_csv(HERE/"teacher_summary.csv",float_format="%.8f")
    decisions=[]
    for ds in DATA:
        for h in FOLDS:
            v=x.query("ds==@ds and a!=@h and b!=@h and seed!=0")
            assert not v.person_fold.eq(h).any()
            assert v.groupby(["person","axes","plus"]).size().eq(6).all()
            z=v.groupby(["person","axes","plus"]).soft_NLL.mean().groupby("plus").mean()
            decisions.append(dict(ds=ds,h=h,n=v.person.nunique(),raw_fit=z[0],mixed_fit=z[1],
                                  use_extra=int(z[1]<z[0])))
    lock = pd.DataFrame(decisions)
    lock.to_csv(HERE/"teacher_lock.csv",index=False)
    print(report.round(5).to_string(),lock.to_string(index=False),sep="\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    RUN.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for ds in DATA:
            measure(ds,pool)
    summarize()
