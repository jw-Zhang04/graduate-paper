"""Score only original training windows, holding out their people from each tree."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent/'coarse_prior_20270102'))
from coarse_training import vt, torch, base, DATA, OUT, cases, stream, mech, tc, LABELS, N
from perf3_run import load_recipe, pairs_for, INNER, inner_path

RUN = vt.RUN / D.name


def prepare(ds, lock):
    d, raw, x, ev, _ = vt.load(ds)
    cache = pd.read_csv(OUT/f'{ds}_d.csv.gz')
    for col in ('fold','person','y'):
        np.testing.assert_array_equal(cache[col], d[col])
    with np.load(OUT/f'{ds}_data.npz') as src:
        np.testing.assert_array_equal(src['x'], x.numpy())
    for h in vt.FOLDS:
        dest = RUN/f'tree_{ds}_{h}.npz'
        if dest.exists():
            continue
        sel = d.fold.ne(h).to_numpy()
        t = d[sel].reset_index(drop=True)
        assert set(t.person).isdisjoint(ev[ev.fold==h].person)
        sub = vt.partition(ds, t)
        ref = pd.read_csv(vt.RUN/f'pool_{ds}_{h}.csv').set_index('person')
        np.testing.assert_array_equal(sub, ref.teacher_sub.loc[t.person])
        feat = vt.ce.train.teacher_features(raw[sel])
        extra = vt.view(raw[sel], x[sel], t.y.nunique(), 40+h, 24800) if lock.loc[(ds,h),'use_extra'] else None
        q = np.full((len(t), t.y.nunique()), np.nan, 'f')
        def score(j):
            net = vt.fit_tree(t, sub, feat, extra, j, 64)
            np.testing.assert_array_equal(net.classes_, np.arange(q.shape[1]))
            q[sub==j] = net.predict_proba(feat[sub==j])
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(score, vt.FOLDS))
        assert np.isfinite(q).all() and q.min()>=0
        np.testing.assert_allclose(q.sum(1), 1, atol=2e-7)
        np.savez_compressed(dest, q=q, y=t.y.values, person=t.person.values, sub=sub)
        print(ds,h,len(t),'OOF',flush=True)


if __name__ == '__main__':
    RUN.mkdir(exist_ok=True)
    base.setup()
    lock = load_recipe()
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in DATA:
            prepare(ds, lock)
    torch.cuda.synchronize()
