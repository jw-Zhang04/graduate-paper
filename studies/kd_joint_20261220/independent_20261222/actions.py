"""Descriptive follow-up only. Attribute native macro-F1 to directed mistakes before merging labels."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
VIEWS = ROOT / "reviewer_20261222/views/results"
sys.path.insert(0, str(ROOT / "review_7d3a564"))
from audit_mechanism import credit, ce, FOLDS
sys.path.insert(0, str(ROOT / "stairs_control"))
from stair_effects import describe

LABELS = {"KU": "down up walk run stand sit", "MOT": "down up walk run stand sit",
          "WISDM": "walk run stairs sit stand", "AICOS": "walk run up down sit stand"}
PAIRS = ["E-PG", "E-CE", "PG-CE"]


def split_edges(y, a, b, k):
    def count(p):
        m = np.bincount(k*y + p, minlength=k*k).reshape(k, k)
        return m, m.diagonal(), m.sum(0)+m.sum(1)

    ma, ta, da = count(a)
    mb, tb, db = count(b)
    assert np.all(da > 0) and np.all(db > 0)
    diff = ma - mb
    np.fill_diagonal(diff, 0)

    def changes(hit, fp):
        return -diff * ((hit-fp)[:, None]+fp[None, :]) * (100/k)

    # Existing window allocation, regrouped by the actual and reported class of each mistake.
    main = changes(1/da+1/db, (ta+tb)/(da*db))
    np.testing.assert_allclose(main.sum(1), np.bincount(y, weights=credit(y, a, b, k)), atol=1e-11, rtol=0)
    # Alternative symmetric decomposition of the same endpoints used in phase 3.
    alt = changes(4/(da+db), 2*(ta/da+tb/db)/(da+db))
    expected = 200*(ta/da-tb/db).mean()
    np.testing.assert_allclose([main.sum(), alt.sum()], expected, rtol=0, atol=1e-10)
    return ma, mb, main, alt


def panel(key):
    ds = "WISDM" if key == "deep" else key
    native = LABELS[ds].split()
    merged = np.array(["stairs" if a in ("up", "down") else a for a in native])
    k = len(native)
    fresh = key == "AICOS"
    table = pd.read_csv(OUT/"evaluation.csv" if fresh else ROOT/"selection/results"/ds/"evaluation.csv.gz")
    src = OUT/"paired" if fresh else VIEWS/key
    rows = []
    stairs = np.zeros((3,3),dtype=int)
    for h in FOLDS:
        t = table[table.fold == h].reset_index(drop=True)
        for seed in ce.SEEDS:
            with np.load(src/f"fold{h}_{seed}.npz") as f:
                z = {a:f[a if fresh or a=="CE" else "sync"+a][:len(t)] for a in ("CE","E","PG")}
            assert all(v.shape==(len(t),k) for v in z.values())
            if fresh:
                y = t.y.to_numpy()
                take = merged[y] == "stairs"
                def state(a):
                    p = z[a].argmax(1)
                    return np.where(p==y, 0, np.where(merged[p]=="stairs",1,2))[take]
                stairs += np.bincount(3*state("PG")+state("E"), minlength=9).reshape(3,3)
            for p, g in t.groupby("person"):
                y = g.y.to_numpy()
                pred = {a:v[g.index].argmax(1) for a,v in z.items()}
                for pair in PAIRS:
                    a,b = pair.split("-")
                    ma, mb, score, alt = split_edges(y, pred[a], pred[b], k)
                    for i in range(k):
                        n = (merged[y]==merged[i]).sum()
                        for j in range(k):
                            if i != j:
                                rows.append((key,pair,h,p,seed,merged[i],merged[j],ma[i,j],mb[i,j],
                                             (ma[i,j]-mb[i,j])*100/n,score[i,j],alt[i,j]))
    if fresh:
        assert stairs.sum() == (merged[table.y.to_numpy()] == "stairs").sum()*len(ce.SEEDS)
        labels = ["correct","opposite_direction","outside_stairs"]
        pd.DataFrame(stairs,index=labels,columns=labels).to_csv(OUT / "stairs_pg_to_e.csv",index_label="PG_to_E")
    names = "panel pair h person seed truth report after before rate points alternate".split()
    frame = pd.DataFrame(rows,columns=names)
    data = frame.groupby(names[:7], as_index=False)[names[7:]].sum()
    stored = pd.read_csv(OUT/"contrasts.csv" if fresh else VIEWS/key/"contrasts.csv")
    for pair in PAIRS:
        name = pair if fresh else {"E-PG":"syncE-syncPG","E-CE":"syncE-CE","PG-CE":"syncPG-CE"}[pair]
        take = stored[stored.pair == name]
        if fresh:
            take = take[take.step == "600"]
        values = take.set_index("metric")["mean"]
        q = data[data.pair == pair]
        np.testing.assert_allclose(q.points.sum() / (table.person.nunique()*len(ce.SEEDS)),values.F1,atol=1e-10, rtol=0)
        sr = q[(q.truth=="stairs") & (q.report=="run")]
        np.testing.assert_allclose(sr.rate.mean(),values.stairs_run,atol=1e-10, rtol=0)
    return data


def summarize():
    data = pd.concat([panel(key) for key in ("KU","MOT","WISDM","deep","AICOS")],ignore_index=True)
    who = ["panel","pair","h","person"]
    keys = ["truth","report"]
    per = data.groupby(who+keys)[["rate","points","alternate"]].mean().reset_index()
    count = data.groupby(["panel","pair",*keys])[["after","before"]].sum()
    count["more_errors"] = count.after - count.before
    edges = per.groupby(["panel","pair",*keys]).agg(
        points=("points","mean"), alternate=("alternate","mean"), rate=("rate","mean"),
        median_rate=("rate","median"), up=("rate",lambda x:(x>1e-9).sum()),
        down=("rate",lambda x:(x< -1e-9).sum()), n=("rate","size")).join(count)
    summaries = []
    for (key,pair,truth), g in data.groupby(["panel","pair","truth"]):
        users = g.groupby(["h","person","seed"])[["points","alternate"]].sum()
        r = describe(users.points, panel=key, pair=pair, truth=truth)
        r["points"] = r.pop("mean")
        r["alternate"] = users.alternate.mean()
        r["alt_down"] = int((users.alternate.groupby("person").mean() < -1e-9).sum())
        r["net_correct"] = int((g.before - g.after).sum())
        summaries.append(r)
    groups = pd.DataFrame(summaries).set_index(["panel","pair","truth"])
    per.to_csv(OUT/"edges_person.csv.gz",index=False)
    edges.to_csv(OUT/"edges.csv")
    groups.to_csv(OUT/"by_action.csv")
    print(groups.xs("E-PG",level="pair").points.unstack().round(4))
    print(edges.xs(("E-PG","stairs","run"),level=["pair","truth","report"]).round(4))


if __name__ == "__main__":
    summarize()
