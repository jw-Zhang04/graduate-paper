"""Post-hoc review. Recount signed RLVS changes and MotionSense error agreement without fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JOINT = HERE.parent
MOT = JOINT/"motion_kd"
REL = MOT/"reliability"/"results"
VIDEO = JOINT.parents[1]/"experiments/video_kd_pilot/training_audit_20261212/results/corrected"


def video():
    d = pd.read_csv(VIDEO/"partitions.csv")
    rows = []
    for label, file in (("E", "primary"), ("D", "shared0")):
        runs = pd.read_csv(VIDEO/f"runs_{file}.csv")
        with np.load(VIDEO/f"predictions_{file}.npz") as z:
            assert z["epochs"][-1] == 30
            for name in z.files:
                if not name.endswith("_rows"):
                    continue
                key = name[:-5]
                ix = z[name]
                assert np.all(d[key[0]].to_numpy()[ix] == int(key[1]))
                for i, score in zip(z[key+"_runs"], z[key+"_margins"][:, -1], strict=True):
                    run = runs.iloc[i]
                    if run.arm == ("kd" if label == "E" else "shared0"):
                        rows.append((key, run.seed, label, ix, score.astype(float)))
    t = pd.DataFrame(rows, columns=["split", "seed", "arm", "ix", "score"])
    result = []
    for (split, seed), group in t.groupby(["split", "seed"]):
        e, b = group.set_index("arm").loc[["E", "D"]].itertuples()
        np.testing.assert_array_equal(e.ix, b.ix)
        y, source = d.iloc[e.ix][["label", "group"]].to_numpy().T
        p, n = np.where(y == 1)[0], np.where(y == 0)[0]
        def ranking(s):
            return np.sign(s[p, None] - s[n])
        change = 50*(ranking(e.score)-ranking(b.score))
        flip = (e.score > 0) != (b.score > 0)
        selected = change[flip[p, None] | flip[n]]
        same = source[p, None] == source[n]
        def nll(s, t):
            return np.logaddexp(0, (1-2*y)*s/t).mean()
        nll_change = [nll(e.score, t)-nll(b.score, t) for t in (1, 2.5)]
        result.append((split, seed, change.mean(), abs(change).mean(),
                       selected.clip(min=0).sum()/change.size, selected.clip(max=0).sum()/change.size,
                       same.mean(), change[same].sum()/change.size, change[~same].sum()/change.size,
                       *nll_change))
    columns = "split seed auc gross changed_up changed_down within_share within between nll_t1 nll_t2p5"
    r = pd.DataFrame(result, columns=columns.split())
    assert len(r) == 240
    np.testing.assert_allclose(r.auc, r.within+r.between, atol=1e-12)
    source = pd.read_csv(JOINT/"video_pairs.csv")
    np.testing.assert_allclose(r.auc.mean(), 100*source.auc.mean(), atol=1e-9)
    np.testing.assert_allclose(r.nll_t1.mean(), source.nll.mean(), atol=1e-7)
    np.testing.assert_allclose((r.changed_up+r.changed_down).mean(), 100*source.auc_changed.mean(), atol=1e-9)
    r.to_csv(HERE/"video.csv", index=False)
    print("RLVS", r.mean(numeric_only=True).round(6).to_dict())


def motion():
    d = pd.read_csv(JOINT/"base_ce/compact/results/MOT/index.csv.gz")
    y = d.y.to_numpy()
    counts = np.zeros((len(d), 6), dtype=int)
    with np.load(MOT/"results/targets.npz") as z:
        for j in range(4):
            ix = d.index[d.fold != j]
            counts[ix, z[f"E{j}"].argmax(1)] += 1
    assert np.all(counts.sum(1) == 3)
    counts[d.index, y] = 0
    conflict = counts.max(1) >= 2
    with np.load(REL/"decisions.npz") as z:
        pred = dict(zip(z["arms"], z["pred"].transpose(1, 0, 2)))
    original = d.groupby(["person", "y", "trial"]).score.transform("any")
    masks = {"index": d.score, "remainder": original & ~d.score, "other": ~original,
             "all": np.ones(len(d), bool)}
    assert np.array_equal(sum(m.astype(int) for m in list(masks.values())[:3]), np.ones(len(d)))
    result = []
    for name, mask in masks.items():
        use = np.asarray(mask) & conflict
        target = np.eye(6)[counts[use].argmax(1)]
        group = d[use].groupby(["person", "y", "trial"]).ngroup().to_numpy()
        # Exact expectation over uniform permutations of rival identities among conflict windows.
        freq = np.zeros((group.max()+1, 6))
        np.add.at(freq, group, target)
        mixed = (freq > 0).sum(1) > 1
        mean = (freq / freq.sum(1, keepdims=True))[group]
        for key in ("E-H", "E-R", "E-K", "H-D"):
            new, old = [pred[k] for k in key.split("-")]
            win = (new == y).astype(int) - (old == y)
            a, b = new[:, use], old[:, use]
            delta = np.eye(6)[a]-np.eye(6)[b]
            wrong = (a != y[use]) & (b != y[use])
            values, signs = [], []
            for take in (~wrong, wrong):
                effect = (delta*take[:, :, None]).sum(0)
                observed, expected = (effect*target).sum(), (effect*mean).sum()
                values.extend([observed, expected, observed-expected])
                excess = (effect*(target-mean)).sum(1)
                people = pd.Series(excess).groupby(d.person.to_numpy()[use]).sum()
                np.testing.assert_allclose(people.sum(), observed-expected, atol=1e-10)
                signs.extend([(people > 1e-10).sum(), (people < -1e-10).sum()])
            np.testing.assert_allclose(values[0]+values[3], (delta*target).sum(), atol=1e-12)
            result.append((name, key, mask.sum(), use.sum(), len(freq), mixed.sum(), mixed[group].sum(),
                           win[:, mask].sum(), win[:, use].sum(), win[:, use & (y == 2)].sum(), *values, *signs))
    columns = ("view pair windows conflicts groups mixed_groups mixed_windows net net_conflict walk_conflict "
               "flip_observed flip_expected flip_excess wrong_observed wrong_expected wrong_excess "
               "flip_above flip_below wrong_above wrong_below")
    r = pd.DataFrame(result, columns=columns.split())
    for key, g in r.groupby("pair"):
        for col in ["windows", "conflicts", "net", "net_conflict", "flip_observed", "wrong_observed"]:
            assert g.loc[g.view == "all", col].item() == g.loc[g.view != "all", col].sum()
    r.to_csv(HERE/"direction.csv", index=False)
    print(r.query("view=='other'").round(3).to_string(index=False))


def utd():
    sys.path.insert(0, str(JOINT/"review_b25eccd"))
    from group_test import permute
    base = JOINT/"phase9/results/UTD"
    d = pd.read_csv(base/"index.csv")
    matches = pd.read_csv(base/"CNN/matches.csv", dtype={"held": str})
    matches = matches[matches.held.str.len() == 1]
    assert (matches.KL_P >= matches.KL_R).all()
    rows = []
    for row in matches.itertuples():
        h = int(row.held)
        g = d[(d.fold != h) & ~d["eval"]].copy()
        g["shuffled"] = permute(g.person.values, g.y.values, g.fold.values, "UTD", h, row.seed)
        assert (g.shuffled != g.person).sum() == row.swapped
        columns = ["fold", "y", "person"]
        assert g.groupby(columns).size().eq(2).all()
        groups = g.groupby(columns).shuffled.nunique().groupby(level=[0, 1]).max()
        rows.append((h, row.seed, len(groups), (groups == 1).sum(), row.alpha))
    t = pd.DataFrame(rows, columns="fold seed cells unchanged h_mix".split())
    assert len(t) == 24
    t.to_csv(HERE/"utd.csv", index=False)
    print("UTD", t.unchanged.sum(), t.cells.sum(), t.h_mix.mean())


if __name__ == "__main__":
    video()
    motion()
    utd()
