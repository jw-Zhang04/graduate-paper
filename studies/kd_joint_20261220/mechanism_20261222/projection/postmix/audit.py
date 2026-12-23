"""Replay the original training targets, with no test scores or student fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from frontier import frontier, protect

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from targets import SOFT, teacher_parts, projected, balance_rivals, total
from strength.support import PANEL, cells, archive
from allocation import ROOT, ce

DROP = .01  # One probability point, a sensitivity check in target space.


def pairs(ell, a, p, m, v):
    # Two independent draws under batch weights. Equal teacher levels do not contribute.
    coef = a * (2 * a.cumsum() - 1 - a)
    t = logit(p)
    diff = logit(v) - t
    up = total_pairs = 0.
    for start in range(0, len(a), 512):
        i = slice(start, start+512)
        ok = ell[None,:] > ell[i,None] + 1e-10
        total_pairs += a[i] @ (ok @ a)
        up += a[i] @ ((ok & (diff[None,:] > diff[i,None] + 1e-10)) @ a)
    return dict(M_gap=coef @ logit(m) / (coef @ t), V_gap=coef @ logit(v) / (coef @ t),
                V_pair_up=up / total_pairs)


def group(ell, w, p):
    a = w / w.sum()
    beta = a @ p
    r0, rm, m, rv, v = frontier(ell, a, p, SOFT)
    assert r0 < rv < rm < 1
    floor = protect(ell, a, p, r0)
    assert floor[-1] < p[-1]
    active = (v-p).max() > DROP
    rc, c = frontier(ell,a,p,SOFT,DROP)[3:] if active else (rv,v)
    assert r0 < rc <= rv + 1e-11 and (c-p).max() <= DROP + 1e-12
    for x, r in ((m, rm), (v, rv), (floor, r0), (c, rc)):
        dz = np.diff(logit(x))
        assert np.all(dz >= r * np.diff(ell) - 1e-11) and np.all(dz <= np.diff(ell) + 1e-11)
        assert x[-1] <= p[-1]+1e-12 and abs(a @ x - beta) < 1e-12
    assert max(abs(m[-1]-p[-1]), abs(v[-1]-p[-1])) < 1e-12
    var = lambda x: a @ (x - beta)**2
    risk = lambda x: -a @ np.log1p(-x)
    assert var(m) < var(p) and abs(var(v) - var(p)) < 1e-12
    assert risk(m) < risk(p) and risk(v) <= risk(p) + 1e-14
    assert abs(var(floor)-var(p)) < 1e-12 and risk(floor) <= risk(p) + 1e-14
    assert abs(var(c)-var(p)) < 1e-12 and risk(c) <= risk(p) + 1e-14
    assert abs(c[-1]-p[-1]) < 1e-12
    exact = a @ expit(logit(SOFT) + ell - ell[-1]) >= beta
    excess = risk(p) + np.log1p(-beta)
    coef = a * (2*a.cumsum() - 1 - a)
    stats = dict(P2_min=r0, M_min=rm, V_min=rv, M_var=var(m)/var(p),
                 floor_gain_pp=100*(p[-1]-floor[-1]),
                 limited=active, V_over_share=a[v > p+DROP].sum(),
                 cap_min=rc, cap_gap=coef @ logit(c)/(coef @ logit(p)),
                 cap_loss_pp=100*(c-p).max(), cap_var_err=abs(var(c)-var(p)),
                 V_mae_pp=100*a @ abs(v-p), V_max_loss_pp=100*(v-p).max(),
                 V_loss_share=a[v > p + 1e-10].sum(), V_log_gain=risk(p)-risk(v),
                 V_excess_drop=(risk(p)-risk(v))/excess,
                 exact=exact, V_var_err=abs(var(v)-var(p)), **pairs(ell,a,p,m,v))
    return m, v, c, stats


def cell(key, ids, e, train, old):
    panel, h, seed = key
    tr = train[train.fold != h].reset_index(drop=True)
    w = ce.weights(tr.person.to_numpy(), tr.y.to_numpy(), e.shape[1])[ids].reshape(int(old.steps), -1)
    w = (w / w.sum(1, keepdims=True)).ravel()
    frame = tr.iloc[ids].reset_index(drop=True)
    parts = teacher_parts(e, frame)
    one, rivals, ell = parts
    p2, _, ls, _ = projected(parts, frame, w)
    rms = lambda x: np.sqrt(np.average(((x - ls)**2).sum(1), weights=w))
    assert abs(rms(p2) - old.p2_vs_ls) < 1e-9
    p = 1 - p2[one > 0]
    m, v, c = np.empty((3,len(p)))
    grouped = frame.groupby(["person","y"])
    g = grouped.ngroup().to_numpy()
    rows = []
    for ix in grouped.indices.values():
        ix = ix[np.argsort(ell[ix])]
        m[ix], v[ix], c[ix], stats = group(ell[ix], w[ix], p[ix])
        rows.append(stats)
    df = pd.DataFrame(rows)
    check = {}
    for name, x in (("M", m), ("V", v), ("cap", c)):
        q = balance_rivals(one * (1 - x[:,None]) + rivals * x[:,None], frame, w)
        assert np.max(abs(q[one > 0] + x - 1)) < 1e-12
        stored = q.astype("float32")
        err = abs(total(stored - ls, g, w) / np.bincount(g, w)[:,None]).max()
        assert stored.min() > 0 and stored[one > 0].min() > SOFT
        assert abs(stored.sum(1, dtype=float)-1).max() < 2e-7 and err < 1e-7
        check[name+"_mean_error"] = err
        check[name+"_full_rms_ratio"] = rms(q)/rms(p2)
        if name == "cap":
            check["cap_stored_loss_pp"] = 100*(p2[one>0].astype("float32")-stored[one>0]).max()
            assert check["cap_stored_loss_pp"] <= 100*(DROP+1e-7)
    return dict(panel=panel, h=h, seed=seed, rows=len(ids), groups=len(df),
                exact_count=int(df.exact.sum()), M_gap_down=int((df.M_gap < 1-1e-9).sum()),
                V_gap_up=int((df.V_gap > 1+1e-9).sum()), V_log_up=int((df.V_log_gain > 1e-14).sum()),
                V_gain_min=(df.V_min-df.P2_min).min(), V_loss_max_pp=df.V_max_loss_pp.max(),
                limited_count=int(df.limited.sum()), cap_gap_up=int((df.cap_gap>1+1e-9).sum()),
                cap_loss_max_pp=df.cap_loss_pp.max(), cap_var_err_max=df.cap_var_err.max(),
                V_var_err_max=df.V_var_err.max(), **check,
                **df.drop(columns=["exact","V_var_err","limited","cap_var_err","cap_loss_pp"]).mean())


def sources(keys):
    for panel, h, seed, ids, e, _ in cells(keys):
        yield (panel, h, seed), ids, e
    selected = {("paired",h,s) for panel,h,s in keys if panel=="AICOS"}
    for (_,h,s), buf in archive("independent_20261222", ".npz", selected):
        with np.load(buf, allow_pickle=False) as data:
            yield ("AICOS",h,s), data["ids"], data["q_E"]


if __name__ == "__main__":
    old = pd.read_csv(HERE.parent/"training.csv").set_index(["panel","h","seed"])
    inputs = {ds:pd.read_csv(ROOT/"independent_20261222/results/train.csv" if ds=="AICOS" else
                             ROOT/"selection/results"/ds/"train.csv.gz") for ds in set(PANEL.values())|{"AICOS"}}
    rows = []
    for key, ids, e in sources(set(old.index)):
        rows.append(cell(key, ids, e, inputs[PANEL.get(key[0],key[0])], old.loc[key]))
        if len(rows)%24==0:
            print(len(rows), key, flush=True)
    out = pd.DataFrame(rows).sort_values(["panel","h","seed"])
    assert len(out) == 144 and set(out.set_index(["panel","h","seed"]).index) == set(old.index)
    print(out.iloc[:,3:9].sum())
    print(out.groupby("panel")[["P2_min","M_min","V_min","M_gap","V_gap","V_pair_up"]].mean())
    out.to_csv(HERE/"geometry.csv", index=False, float_format="%.12g")
