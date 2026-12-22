"""Label-dependent recombination of frozen held-out student probabilities."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SEEDS = (9101, 9102, 9103, 9201, 9202, 9203)
TEMPERATURES = (2, 1)
EPS = 1e-9


def corners(y, pg, e, temp):
    rows = np.arange(len(y))

    def split(z):
        w = np.exp((z - z.max(axis=1, keepdims=True)) / temp)
        true = w[rows, y]
        w[rows, y] = 0
        rest = w.sum(axis=1)
        return true / rest, w / rest[:, None]

    def predict(odds, other):
        # Normalized vector = [true odds, conditional rivals] / (1 + true odds).
        p = other.copy()
        p[rows, y] = odds
        pred = p.argmax(axis=1)
        np.testing.assert_allclose(p.sum(1), 1 + odds, atol=1e-12, rtol=1e-12)
        peak = other.max(1)
        win = (odds > peak) | ((odds == peak) & (y < other.argmax(1)))
        np.testing.assert_array_equal(pred == y, win)
        return pred

    a, b = split(pg)
    c, d = split(e)
    pred = np.array([predict(a, b), predict(c, b), predict(a, d), predict(c, d)])
    np.testing.assert_array_equal(pred[0], pg.argmax(1))
    np.testing.assert_array_equal(pred[3], e.argmax(1))
    # Reconstruct mixed probabilities separately; keep raw argmax for endpoint ties.
    def probabilities(z):
        q = np.exp(z / temp)
        q /= q.sum(axis=1, keepdims=True)
        truth = q[rows, y]
        q[rows, y] = 0
        return truth, q / q.sum(axis=1, keepdims=True)

    pg_true, pg_other = probabilities(pg)
    e_true, e_other = probabilities(e)
    for i, truth, other in ((1, e_true, pg_other), (2, pg_true, e_other)):
        mixed = other * (1 - truth[:, None])
        mixed[rows, y] = truth
        np.testing.assert_array_equal(pred[i], mixed.argmax(1))
        assert ((mixed == mixed.max(axis=1, keepdims=True)).sum(1) == 1).all()
    return pred, b.argmax(1) == d.argmax(1)


def metrics(y, pred, k):
    pg, m, r, e = pred
    tp = np.array([np.bincount(y[p == y], minlength=k) for p in pred])
    den = np.bincount(y, minlength=k) + np.array([np.bincount(p, minlength=k) for p in pred])
    f = (200 * tp / den).mean(1)

    def wrong_switch(i, j):
        # Symmetric product difference of 2*TP / (true count + predicted count).
        a, b = pred[i], pred[j]
        mask = (a != y) & (b != y) & (a != b)
        c = (tp[i] + tp[j]) / (den[i] * den[j])
        return (c[a[mask]] - c[b[mask]]).sum() * 100 / k

    mass_first, mass_last = f[1] - f[0], f[3] - f[2]
    other_first, other_last = f[2] - f[0], f[3] - f[1]
    mass, other = (mass_first + mass_last)/2, (other_first + other_last)/2
    reroute = (wrong_switch(0, 2) + wrong_switch(1, 3))/2
    assert abs(mass + other - (f[3] - f[0])) < EPS
    for a, b in ((pg, m), (r, e)):
        assert not ((a != y) & (b != y) & (a != b)).any()
    return dict(PG=f[0], M=f[1], R=f[2], E=f[3], delta=f[3]-f[0], mass_first=mass_first,
                mass_last=mass_last, other_first=other_first, other_last=other_last,
                mass=mass, other=other, other_correctness=other-reroute, other_wrong=reroute,
                direct_wrong=wrong_switch(0, 3))


def events(y, pred, same_top):
    pg, m, r, e = pred
    # Sufficiency concerns correctness, not the identity of an erroneous label.
    mass = (m == y) == (e == y)
    other = (r == y) == (e == y)
    category = mass.astype(int) + 2 * other.astype(int)
    fixed, harmed = (pg != y) & (e == y), (pg == y) & (e != y)
    counts = dict(wrong_switch=((pg != y) & (e != y) & (pg != e)).sum())
    for name, take in (("fixed", fixed), ("harmed", harmed)):
        counts[name] = take.sum()
        for j, key in enumerate(("both_needed", "mass_only", "other_only", "either")):
            counts[name + "_" + key] = (take & (category == j)).sum()
        assert sum(v for k, v in counts.items() if k.startswith(name+"_")) == take.sum()
        counts[name + "_same_top"] = (take & same_top).sum()
        counts[name + "_other_only_same_top"] = (take & (category == 2) & same_top).sum()
    return counts, np.where(fixed | harmed, category, -1)


def collect(panel):
    if panel == "AICOS":
        folder = ROOT / "independent_20261222/results"
        test = pd.read_csv(folder / "evaluation.csv")
        prefix, models = "", folder / "paired"
        levels = pd.read_csv(folder / "levels.csv").query("step == 600 and pool == 'test'")
        changes = pd.read_csv(folder / "changes.csv").query("pair == 'E-PG'")
    else:
        data = "WISDM" if panel == "deep" else panel
        folder = ROOT / "reviewer_20261222/views/results" / panel
        test = pd.read_csv(ROOT / "selection/results" / data / "evaluation.csv.gz")
        prefix, models = "sync", folder
        levels = pd.read_csv(folder / "levels.csv")
        changes = pd.read_csv(folder / "changes.csv").query("pair == 'syncE-syncPG'")
    k = test.y.nunique()
    assert test.groupby("person").fold.nunique().eq(1).all()
    rows, totals = [], []
    for fold, held in test.groupby("fold"):
        y = held.y.to_numpy()
        for seed in SEEDS:
            with np.load(models / f"fold{fold}_{seed}.npz") as f:
                pg, e = (f[prefix + arm][:len(y)].astype(float) for arm in ("PG", "E"))
            for temp in TEMPERATURES:
                pred, same_top = corners(y, pg, e, temp)
                counts, category = events(y, pred, same_top)
                for name, z in (("PG", pg), ("E", e)):
                    counts[name + "_ties"] = ((z == z.max(1, keepdims=True)).sum(1) > 1).sum()
                if temp == 2:
                    primary = category
                counts["changed_from_T2"] = (category != primary).sum()
                totals.append(dict(T=temp, decisions=len(y), **counts))
                for person, ix in held.groupby("person").indices.items():
                    rows.append(dict(T=temp, person=person, h=fold, seed=seed, windows=len(ix),
                                     **metrics(y[ix], pred[:, ix], k)))
    raw = pd.DataFrame(rows)
    users = raw.groupby(["T", "person"], sort=False)
    assert users.size().eq(len(SEEDS)).all()
    people = users.mean().drop(columns="seed").reset_index().astype({"h": int, "windows": int})
    counts = pd.DataFrame(totals).groupby("T", sort=False).sum()
    assert counts.decisions.eq(len(test)*len(SEEDS)).all()
    for name in ("fixed", "harmed"):
        assert counts[name].eq(changes[name].sum()).all()
    summary = people.drop(columns=["person", "h", "windows"]).groupby("T", sort=False).mean()
    for name in ("PG", "E"):
        np.testing.assert_allclose(summary[name], levels.set_index("arm").F1[prefix+name], atol=EPS, rtol=0)
    for col in ("delta", "mass", "other"):
        summary[col + "_down"] = (people[col] < -EPS).groupby(people["T"]).sum()
    summary.insert(0, "people", test.person.nunique())
    return summary.reset_index().assign(panel=panel), counts.reset_index().assign(panel=panel), people.assign(panel=panel)


if __name__ == "__main__":
    tables = zip(*(collect(p) for p in ("KU", "MOT", "WISDM", "deep", "AICOS")))
    for name, results in zip(("corners", "events", "people"), tables):
        out = pd.concat(results, ignore_index=True)
        out.insert(0, "panel", out.pop("panel"))
        out.to_csv(OUT / (name + ".csv"), index=False, float_format="%.9f")
