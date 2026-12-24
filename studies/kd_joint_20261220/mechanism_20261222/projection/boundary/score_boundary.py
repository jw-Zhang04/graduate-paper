"""Paired score paths. Never use external outcomes for training or checkpoint selection."""
from io import BytesIO
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent
K = P.parents[1]
sys.path[:0] = [str(P), str(P.parent), str(K)]
from targets import projected, teacher_parts
from allocation import ce
from strength.support import ARCHIVE
from projection.analyze import SEEDS, weight_draw
from projection.relations.paths.analyze_paths import LABELS, manifest

DATA = ("KU", "MOT", "WISDM", "AICOS")
ARMS = ("P2", "C", "RotP", "LS10")
PAIRS = (("P2", "C"), ("P2", "RotP"), ("P2", "LS10"), ("C", "LS10"))
INDEX = ["ds", "fold", "person", "seed", "pct"]


def reference(ds, frame, *, refresh=False):
    special = ds == "AICOS"
    if special:
        if not refresh:
            with np.load(HERE / "matched/old_offline.npz") as saved:
                r = saved["AICOS_rivals"]
            ok = frame.paired.to_numpy()
            assert r.shape == (len(frame),frame.y.nunique()) and not r[~ok].any()
            assert abs(r.sum(1)).max()<1e-10 and abs(r[np.arange(len(frame)),frame.y]).max()<1e-12
            return ok,r
        member = (K / "independent_20261222/results/teacher_outer.npz").relative_to(K.parents[1])
        src = BytesIO(subprocess.check_output(["tar.exe", "-xOf", str(ARCHIVE / "independent_20261222.tar.zst"),
                                               member.as_posix()]))
        pd.testing.assert_frame_equal(frame[frame.paired].reset_index(drop=True),
                                      pd.read_csv(K / "independent_20261222/results/train.csv"))
    else:
        src = P.parent / "transfer" / f"{ds}.npz"
    r = np.zeros((len(frame), frame.y.nunique()))
    with np.load(src) as saved:
        ok = frame.paired.to_numpy() if special else saved["valid"]
        for h in range(4):
            take = (frame.fold.to_numpy() == h) & ok
            t = frame[take].reset_index(drop=True)
            for v in set(range(4)) - {h}:
                if special:
                    e = ce.train.soften(saved[f"h{h}v{v}"].astype("float32")).astype("float32")
                else:
                    e = saved[f"original_{h}_{v}"]
                q, c, _, _ = projected(teacher_parts(e.astype(float), t), t, np.ones(len(t)))
                r[take] += (q - c) / 3
    assert abs(r.sum(1)).max() < 1e-10 and abs(r[np.arange(len(frame)), frame.y]).max() < 1e-12
    assert frame[ok].groupby("person").y.nunique().eq(r.shape[1]).all()
    return ok, r


def f1(y, pred, k):
    cm = np.bincount(y*k + pred, minlength=k*k).reshape(k, k)
    return 200 * cm.diagonal() / (cm.sum(0) + cm.sum(1))


def geometry(z, y):
    i = np.arange(len(y))
    truth = z[i, y]
    other = z.copy()
    other[i, y] = -np.inf
    rival = other.argmax(1)
    avg = (z.sum(1) - truth) / (z.shape[1] - 1)
    return truth - avg, other[i, rival] - avg, rival


def competitor(y, r, z):
    # This anchor never saw a teacher. Its most competitive wrong label is selected without P2.
    a, b, j = geometry(z, y)
    excess = r[np.arange(len(y)), j] * 100
    order = np.argsort(abs(a-b)/z.std(1), kind="stable")
    cut = len(y)//5
    return dict(excess=excess.mean(), near=excess[order[:cut]].mean(),
                far=excess[order[cut:]].mean(), pushed=100*(excess>0).mean(),
                n=len(y), near_n=cut)


def split(y, r, z0, z1):
    k = r.shape[1]
    v = z1 - z0
    inner = (v*r).sum()
    signal = r * (inner / (r*r).sum())
    assert abs(((v-signal)*r).sum()) < 1e-9
    energy = (signal**2).sum() / ((v-v.mean(1, keepdims=True))**2).sum()
    a, b, j = geometry(z0, y)
    c, d, l = geometry(z1, y)
    # First and last insertion of the projected component. A new competitor can overtake the old one.
    plus, minus = z0 + signal, z1 - signal
    _, first, _ = geometry(plus, y)
    _, without, _ = geometry(minus, y)
    direct = ((b-first) + (without-d)) / 2
    old = np.arange(len(y)), j
    switch = z1[np.arange(len(y)), l] - z1[old]
    change = c-d-a+b
    assert switch.min() >= 0 and np.max(abs(change - (v[np.arange(len(y)),y]-v[old]-switch))) < 1e-9
    pred, end, add, remove = (s.argmax(1) for s in (z0,z1,plus,minus))
    base, final = pred == y, end == y
    fixed, harmed = ~base & final, base & ~final
    rate = lambda mask: 100 * mask.mean()
    one = lambda p: f1(y, p, k).mean()
    # Mix the true-vs-mean contrast and the whole centered wrong-class vector.
    def mix(ratio):
        # Scale the second model's scores, keeping both endpoint predictions fixed.
        x = c * ratio
        w = d * ratio
        return (np.where((x > b) | ((x == b) & (y < j)), y, j),
                np.where((a > w) | ((a == w) & (y < l)), y, l))

    truth_only, rivals_only = mix(1.)
    truth_credit = ((truth_only == y).astype(float) - base + final - (rivals_only == y)) / 2
    assert np.all(truth_credit[fixed] >= 0) and np.all(truth_credit[harmed] <= 0)
    truth_f = (one(truth_only)-one(pred) + one(end)-one(rivals_only)) / 2
    rival_f = (one(rivals_only)-one(pred) + one(end)-one(truth_only)) / 2
    assert abs(truth_f+rival_f - (one(end)-one(pred))) < 1e-9
    norm0, norm1 = z0.std(1), z1.std(1)
    assert norm0.min() > 0 and norm1.min() > 0
    def contribution(ratio):
        t, u = mix(ratio)
        return (one(t)-one(pred) + one(end)-one(u)) / 2
    per_person = contribution(np.linalg.norm(norm0) / np.linalg.norm(norm1))
    per_window = contribution(norm0 / norm1)
    left, right = z0/norm0[:, None], z1/norm1[:, None]
    scaled_inner = ((right-left)*r).sum()
    scaled_signal = r * (scaled_inner / (r*r).sum())
    scaled_add = (left+scaled_signal).argmax(1)
    scaled_remove = (right-scaled_signal).argmax(1)
    scaled_f = (one(scaled_add)-one(pred)+one(end)-one(scaled_remove))/2
    first_f = one(add) - one(pred)
    last_f = one(end) - one(remove)
    return dict(M=inner/len(y), energy=100*energy, true_gap=(c-a).mean(), rival_gap=(d-b).mean(),
                margin=change.mean(), switch=rate(j!=l), switch_cost=switch.mean(),
                rival_push=rate(signal[old]>0), aligned_margin=direct.mean(),
                truth_F1=truth_f, rivals_F1=rival_f, truth_fix=rate(fixed*truth_credit),
                norm_person_F1=per_person, norm_window_F1=per_window,
                scaled_M=scaled_inner/len(y), scaled_aligned_F1=scaled_f,
                fix_switch=rate(fixed & (j!=l)), harm_switch=rate(harmed & (j!=l)),
                truth_harm=-rate(harmed*truth_credit), rival_only_fix=rate(fixed & (rivals_only==y)),
                rival_only_harm=rate(harmed & (rivals_only!=y)),
                first_F1=first_f, last_F1=last_f, aligned_F1=(first_f+last_f)/2,
                F1=one(end)-one(pred), fixed=rate(fixed), harmed=rate(harmed),
                first_fix=rate(~base & (add==y)), first_harm=rate(base & (add!=y)),
                last_fix=rate(final & (remove!=y)), last_harm=rate(~final & (remove==y)),
                same_fix=rate(fixed & (add==y)), same_harm=rate(harmed & (add!=y)),
                needed_fix=rate(fixed & (remove!=y)), needed_harm=rate(harmed & (remove==y)))


def measure(ds):
    frame = manifest(ds)
    names = LABELS[ds].split()
    ok, r = reference(ds, frame)
    print(ds, len(frame), ok.sum(), flush=True)
    logs, analysis, rivals = [], [], []
    with (np.load(P / f"{ds}.npz") as gold, np.load(P / "joint/use" / f"{ds}.npz") as rot,
          np.load(HERE / f"{ds}.npz") as extra):
        for h, ix in frame.groupby("fold").indices.items():
            rows = frame.iloc[ix]
            for seed in SEEDS:
                for pct in (25, 50, 75, 100, 150, 200):
                    pred = {}
                    for arm in ARMS:
                        key = f"fold{h}_{seed}_{arm}"
                        arr = (rot if arm == "RotP" else gold)[key] if pct==100 else extra[f"p{pct}_{key}"]
                        assert arr.shape == (len(rows), len(names)) and np.isfinite(arr).all()
                        pred[arm] = arr.astype(float)
                    for u, ii in rows.groupby("person").indices.items():
                        meta = dict(ds=ds, fold=h, seed=seed, person=u, pct=pct)
                        y = rows.y.to_numpy()[ii]
                        use = ok[ix[ii]]
                        rivals.append(dict(**meta, **competitor(y[use], r[ix[ii]][use], pred["LS10"][ii][use])))
                        good = {a: z[ii].argmax(1) == y for a,z in pred.items()}
                        for arm in ARMS:
                            z = pred[arm][ii]
                            score = z.argmax(1)
                            cls = dict(zip(names, f1(y, score, len(names))))
                            walk = y == names.index("walk")
                            stairs = [names.index(a) for a in ("up","down","stairs") if a in names]
                            act = dict(walk_stairs=100*np.isin(score[walk], stairs).mean(),
                                       stand_sit=100*(score[y == names.index("stand")] == names.index("sit")).mean())
                            logs.append(dict(**meta, arm=arm, F1=np.mean(list(cls.values())),
                                             acc=100*good[arm].mean(), **cls, **act))
                        for after, before in PAIRS:
                            part = split(y[use], r[ix[ii]][use], pred[before][ii][use], pred[after][ii][use])
                            analysis.append(dict(**meta, pair=after+"-"+before, n=use.sum(),
                                                 all_fix=100*(good[after]&~good[before]).mean(),
                                                 all_harm=100*(good[before]&~good[after]).mean(), **part))
    return pd.DataFrame(logs), pd.DataFrame(analysis), pd.DataFrame(rivals)

def summarize(levels, parts, training):
    assert len(levels) == len(parts) == 112*6*6*4
    assert not parts.duplicated(INDEX+["pair"]).any() and not levels.duplicated(INDEX+["arm"]).any()
    full = levels.set_index(INDEX+["arm"])[["F1","acc"]].unstack("arm")
    for a,b in PAIRS:
        ix = parts[parts.pair == a+"-"+b].set_index(INDEX)
        diff = full.xs(a, level="arm",axis=1) - full.xs(b, level="arm",axis=1)
        np.testing.assert_allclose(diff.acc, (ix.all_fix-ix.all_harm).reindex(diff.index), atol=1e-9)
        parts.loc[parts.pair==a+"-"+b,"all_F1"] = diff.F1.reindex(ix.index).to_numpy()
    prev = pd.read_csv(P / "joint/use/effects.csv").query("metric=='F1'").set_index(["panel","comparison"])
    check = parts[parts.pct==100].groupby(["ds","pair"]).all_F1.mean()
    np.testing.assert_allclose(check, prev["mean"].reindex(check.index), atol=1e-8)
    older = K / "review_9e5f09d/responses.csv.gz"
    if older.exists():
        match = parts.query("pct==100 and pair=='P2-C'").merge(pd.read_csv(older),on=["ds","person","seed"],validate="1:1")
        assert len(match) == 540
        np.testing.assert_allclose(match.M, match.M_C, atol=1e-9)
    ix = ["ds","pct","arm"]
    ave = levels.groupby(ix)[["F1","acc"]].mean()
    for col in ["fit_acc","fit_nll","held_acc","held_nll"]:
        w = training[col.split("_")[0]+"_people"]
        ave[col] = training.assign(wx=training[col]*w, w=w).groupby(ix).wx.sum()/training.assign(w=w).groupby(ix).w.sum()
    np.testing.assert_allclose(ave.acc, ave.held_acc, atol=1e-8)
    ave = ave.drop(columns="held_acc")

    def export(t, path):
        overall = t.groupby(level=[1,2]).mean().reset_index().assign(ds="mean")
        pd.concat([t.reset_index(),overall]).to_csv(HERE/path,index=False,float_format="%.9g")

    export(ave,"checkpoints.csv")
    export(parts.drop(columns=["seed","fold","person","n"]).groupby(["ds","pct","pair"]).mean(),"effects.csv")
    rng = np.random.default_rng(20261224)
    rows = []
    end = parts[parts.pct.isin([100,200])]
    keys = ["ds","fold","person","seed","pair"]
    by_point = end.set_index(keys+["pct"])
    diff = by_point.xs(200,level="pct") - by_point.xs(100,level="pct")
    both = pd.concat([end, diff.reset_index().assign(pct="change")])
    for (pair, pct), sub in both.groupby(["pair","pct"],sort=False):
        for var in ["M","scaled_M","aligned_F1","scaled_aligned_F1","all_F1","aligned_margin","first_harm","first_fix"]:
            pooled = []
            for ds, t in sub.groupby("ds"):
                a = t.pivot(index="person",columns="seed",values=var).to_numpy()
                w, s = weight_draw(rng,len(a)),weight_draw(rng,6)
                draws = ((w@a)*s).sum(1)
                pooled.append(draws)
                rows.append([ds,pair,pct,var,a.mean(),*np.quantile(draws,[.025,.975]),(a.mean(1)>1e-10).sum()])
            rows.append(["mean",pair,pct,var,sub.groupby("ds")[var].mean().mean(),
                         *np.quantile(np.mean(pooled,axis=0),[.025,.975]),
                         (sub.groupby(["ds","person"])[var].mean()>1e-10).sum()])
    pd.DataFrame(rows,columns="ds pair pct metric mean low high positive_people".split()).to_csv(
        HERE/"intervals.csv",index=False,float_format="%.9g")
    for name, table in [("scores",levels),("paths",parts)]:
        table.to_csv(HERE/(name+".csv.gz"),index=False,float_format="%.10g",compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    levels, parts, rivals = zip(*(measure(ds) for ds in DATA))
    train = pd.concat([pd.read_csv(HERE/f"{ds}.csv") for ds in DATA],ignore_index=True)
    summarize(pd.concat(levels,ignore_index=True),pd.concat(parts,ignore_index=True),train)
    pd.concat(rivals).to_csv(HERE/"competitors.csv.gz",index=False,float_format="%.10g",
                             compression={"method":"gzip","mtime":0})
