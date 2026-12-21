"""Candidate sets, cross-fitted supervision and selection; no external scores used here."""
import numpy as np
import pandas as pd

from cohorts import FOLDS, SEEDS, ce, steps
from replay import targets

BASE = ("CE",) + tuple("LS"+str(i) for i in (*range(1, 11), 12.5, 15, 17.5, 20, 25))
KD = ("CE", "LS10") + tuple(a+t for a in ("D","H","U","C","E","PH","PG") for t in ("1","2"))
TRIANGLE = tuple(a+t for a in ("H","U","E","C","HU","UE","HUE") for t in ("1","2"))
MENUS = {"baseline": BASE, "teacher": KD, "without_E": tuple(a for a in KD if a not in ("E1","E2")),
         "mix": ("CE","LS10")+TRIANGLE, "forced": TRIANGLE}
INNER = tuple(dict.fromkeys(BASE+KD+TRIANGLE))
FIXED = "CE LS10 D1 D2 H1 H2 U1 U2 E1 E2 C2 G2 PH2 PG2 E_PG PG_E".split()
ROUTES = ("U_G","G_U")
assert len(BASE) == len(KD) == len(MENUS["mix"]) == 16 and len(INNER) == 36


def supervision(train, saved, held):
    suffix = "".join(map(str,held))
    e = saved["E"+suffix]
    assert e.shape == (len(train), train.y.nunique())
    y = train.y.to_numpy()
    w = ce.weights(train.person.to_numpy(), y, e.shape[1])
    soft = e.astype(float)**2
    soft /= soft.sum(1, keepdims=True)
    d = np.stack([np.average(soft[y==c], weights=w[y==c], axis=0) for c in range(e.shape[1])])[y]
    idx = np.arange(len(y)), y
    h = d*((1-soft[idx])/(1-d[idx]))[:,None]
    h[idx] = soft[idx]
    ans = {"D1": d.astype("float32"), "D2": saved["D"+suffix]}
    for t, full, shared in (("1", soft, h), ("2", e, saved["H"+suffix])):
        q = targets(train, full, shared)
        for name in "HUGCEPQ":
            ans[{"P":"PH", "Q":"PG"}.get(name, name)+t] = q[name]
        for mix in ("HU","UE","HUE"):
            target = np.mean([q[a] for a in mix], axis=0, dtype=float).astype("float32")
            np.testing.assert_allclose(target[idx], full[idx], atol=1e-7, rtol=0)
            np.testing.assert_allclose(target.sum(1), 1., atol=2e-7, rtol=0)
            ans[mix+t] = target
        for col in range(e.shape[1]):
            g = y == col
            np.testing.assert_allclose(np.average(full[g], weights=w[g], axis=0),
                                       ans["D"+t][g][0], atol=1e-7, rtol=0)
    return ans


def select(ds, val, test):
    """Use only the three inner validation folds for each h. Fit once per unordered fold pair."""
    assert not val.duplicated(["h","v","person","seed","arm"]).any()
    assert set(val.seed) == set(SEEDS) and set(val.arm) == set(INNER)
    assert (val.h != val.v).all() and np.isfinite(val[["F1","NLL"]]).all().all()
    counts = test.groupby(["fold","person"]).size()
    choices = []
    for h in FOLDS:
        part = val[val.h == h]
        expected = counts.loc[counts.index.get_level_values("fold") != h]
        sizes = part.groupby(["v","person"]).size()
        assert list(sizes.index) == list(expected.index) and sizes.eq(len(SEEDS)*len(INNER)).all()
        assert part.step.eq(steps(ds,h)).all()
        assert part.n.eq([expected[v,u] for v,u in zip(part.v,part.person)]).all()
        mean = part.groupby("arm")[["F1","NLL"]].mean()
        for name, candidates in MENUS.items():
            order = mean.loc[list(candidates)].assign(order=range(len(candidates)))
            rank = order.sort_values(["F1","NLL","order"], ascending=[False,True,True])
            a, b = rank.index[:2]
            choices.append((h, name, a, rank.F1[a], rank.NLL[a], b, rank.F1[a]-rank.F1[b]))
    return pd.DataFrame(choices, columns="h policy arm F1 NLL second lead".split())
