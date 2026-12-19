"""Check observed, zero-support and decision-changing weighted draws by direct sklearn scoring."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PANELS = (-1, 0, 1, 2, 3, 4)
ORDER = [1, 2, 0]
MODES = ("trees128", "trees8", "leaf5", "no_lat")
VIEWS = ("A0", "A36", "A52", "A83", "A84", "B0", "B36", "B52", "B83", "B84", "D")


def direct(y, p, weight):
    return f1_score(y, p, sample_weight=weight, average="macro", labels=np.arange(15), zero_division=0)*100


def identify(base, phase, panel):
    if panel == -1:
        base = ROOT
    return base / "predictions" / f"{phase}_{panel}.npz"


def by_policy(c, names):
    chosen = []
    for name in names:
        learner, family, view = name.split("/")
        if family == "fixed":
            chosen.append(3*MODES.index(learner)+["native","common_g","rms"].index(view))
            continue
        available = [2, 0] if learner == "capacity" else [MODES.index(learner)]
        order = ORDER[:2] if family == "g_rms" else ORDER
        candidates = [3*m+u for u in order for m in available]
        scores = c.reshape(-1, len(VIEWS))[candidates, VIEWS.index(view)]
        chosen.append(candidates[np.argmax(np.round(scores, 10))])
    return chosen


def verify(base):
    d = pd.read_csv(base / "records.csv")
    dev = d[d.part == "dev"].reset_index(drop=True)
    test = d[d.part == "locked"].reset_index(drop=True)
    with np.load(base/"resampling.npz") as f:
        people, w, expected = f["people"], f["weights"], f["scores"]
        choices, names = f["selected"], f["policies"].tolist()
    assert np.array_equal(np.unique(test.person), people)
    assert np.all(w[0] == 1)
    assert np.all(w[1:2001].sum(axis=1) == len(people))
    assert np.array_equal(w[2001:], 1-np.eye(len(people)))
    for _, sub in dev.groupby("fold"):
        keep = np.isin(people, sub.person)
        assert (w[1:2001, keep].sum(axis=1) == keep.sum()).all()
    idx = np.searchsorted(people, test.person)
    support = np.stack([w[1:2001, idx[test.class_id == i]].sum(axis=1) for i in range(15)])
    missing = np.where((support == 0).any(axis=0))[0] + 1
    a0, a83 = (names.index("trees128/all/"+v) for v in ("A0","A83"))
    any_change = np.flatnonzero(np.any(choices[:, 1:2001, a0] != choices[:, :1, a0], axis=0))+1
    draws = sorted(set([0, 1, 271, 2001, 2000+len(people)]+list(missing[:1])+list(any_change[:1])))
    rows = []
    for j, f in enumerate(PANELS):
        allowed = dev.fold != f
        meta = dev[allowed]
        y = meta.class_id.to_numpy().repeat(2)
        person = np.searchsorted(people, meta.person).repeat(2)
        with np.load(identify(base, "roles", f)) as data:
            p = data["pred"]
            assert np.array_equal(data["idx"], np.flatnonzero(allowed))
        for b in draws:
            np.testing.assert_array_equal(by_policy(expected[j,b], names), choices[j,b])
        # Recompute both full 40-seed A0 and A83 choices on the most informative draw.
        b = int(any_change[0] if len(any_change) else draws[1])
        errors = []
        for v in (0, 3):
            direct_scores = []
            for u in ORDER:
                exact = np.mean([direct(y, q.ravel(), w[b, person]) for q in
                                 p[:, 0, u, :, v].reshape(80, len(y))])
                errors.append(abs(exact-expected[j, b, 0, u, v]))
                direct_scores.append(exact)
            chosen = ORDER[np.argmax(np.round(direct_scores, 10))]
            assert chosen == choices[j, b, (a0 if v == 0 else a83)]
        assert max(errors) < 1e-9
        rows.append(dict(stage="inner", scope=f, draw=b, scores=len(errors)*80, max_error=max(errors)))
    with np.load(base/"outer_by_seed.npz") as z:
        resampled = z["resampled"]
        np.testing.assert_array_equal(z["policies"], names)
    by_fold = {}
    for panel in PANELS:
        with np.load(identify(base, "outer", panel)) as archive:
            by_fold[panel] = archive["pred"]
            assert np.array_equal(archive["idx"], np.flatnonzero((test.fold==panel) | (panel==-1)))
    for r, regime in enumerate(("known","unseen")):
        panels = [-1] if r == 0 else list(range(5))
        y = test.class_id.to_numpy().repeat(3)
        for b in draws:
            errors = []
            for strategy in (0, 1):
                for i in (a0, a83, names.index("capacity/all/D")):
                    mixed = np.full((40, len(test), 3), -1, dtype=np.int8)
                    for fold in panels:
                        keep = (test.fold == fold).to_numpy() | (fold == -1)
                        m, u = divmod(choices[fold+1, b if strategy else 0, i], 3)
                        assert (mixed[:, keep] == -1).all()
                        mixed[:, keep] = by_fold[fold][m, u]
                    assert mixed.min() >= 0
                    score = np.mean([direct(y, q.ravel(), w[b, idx].repeat(3)) for q in mixed])
                    errors.append(abs(score-resampled[r, strategy, b, i]))
            assert max(errors) < 1e-9
            rows.append(dict(stage="outer", scope=regime, draw=b, scores=len(errors)*40, max_error=max(errors)))
    table = pd.DataFrame(rows)
    table.to_csv(base / "verification_weights.csv", index=False)
    print("Direct weighted seed scores", table.scores.sum(), "max error", table.max_error.max())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--balanced", action="store_true")
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        verify(ROOT/"balanced" if args.balanced else ROOT)
