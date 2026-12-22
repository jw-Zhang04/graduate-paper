"""Distinguish actual cross-fitted training targets from offline teacher references."""
from itertools import combinations
import sys
from scipy.special import softmax

from student import HERE, BASE, OUT, CE, FOLDS, SEEDS, ce, pd, np, torch
from deep_fit import MEMBERS, TEACH
from run_selection import teacher_dir

TREE = teacher_dir("WISDM")
FIELDS = ["F1", "walk", "jog", "stairs", "sit", "stand", "walk_stairs", "stairs_walk", "stairs_jog"]


def measurements(y, p):
    cm = np.bincount(5 * y + p, minlength=25).reshape(5, 5)
    n = cm.sum(1)
    f1 = 200 * (cm.diagonal() / (n + cm.sum(0))).mean()
    pct = cm * (100 / n)[:, None]
    return [f1, *pct.diagonal(), pct[0, 2], pct[2, 0], pct[2, 1]]


def collect(rows, d, h, name, seed, index, p):
    assert len(index) == len(p) and np.isfinite(p).all()
    for (fold, u), g in d.iloc[index].reset_index(drop=True).groupby(["fold", "person"]):
        values = measurements(g.y.to_numpy(), p[g.index])
        rows.append((h, fold, u, name, seed, len(g), *values))


def member_probs(d, held, reference=None):
    key = "".join(map(str, held))
    use = d.fold.isin(held)
    idx = np.flatnonzero(use)
    ps = []
    for s in MEMBERS:
        path = TEACH / f"held{key}_{s}"
        checkpoint = torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu")
        assert checkpoint["excluded"] == list(held)
        assert set(checkpoint["people"]) == set(d.person[~use])
        assert set(checkpoint["people"]).isdisjoint(d.person[use])
        with np.load(path.with_suffix(".npz")) as pred:
            np.testing.assert_array_equal(pred["index"], idx)
            if reference is None:
                z = pred["logits"]
            else:
                np.testing.assert_array_equal(pred["ref_index"], reference)
                z = pred["ref_logits"]
            ps.append(softmax(z.astype(float), axis=1))
    avg = np.mean(ps, axis=0).astype("float32")
    return idx, np.asarray(ps), ce.train.soften(avg).astype("float32")


def summary(df, comparisons, stem):
    people = df.groupby(["v", "person", "arm"])[FIELDS].mean()
    a = people.groupby("arm").mean()
    a.to_csv(OUT / f"{stem}_quality.csv")
    print(a.round(3).to_string())
    l = []
    for a, b in comparisons:
        diff = people.xs(a, level="arm") - people.xs(b, level="arm")
        assert len(diff) == 48 and np.isfinite(diff).all().all()
        rng = np.random.default_rng(22122026)
        weights = rng.multinomial(48, np.ones(48) / 48, size=25000) / 48
        low, high = np.percentile(weights @ diff.to_numpy(), [2.5, 97.5], axis=0)
        folds = diff.groupby("v").mean()
        for k, name in enumerate(FIELDS):
            x = diff[name]
            l.append(
                (
                    a + "-" + b,
                    name,
                    x.mean(),
                    low[k],
                    high[k],
                    x.median(),
                    (x > 1e-9).sum(),
                    (x < -1e-9).sum(),
                    (folds[name] > 0).sum(),
                    *folds[name],
                )
            )
    stats = pd.DataFrame(l, columns="pair metric mean low high median up down folds_up f0 f1 f2 f3".split())
    stats.to_csv(OUT / f"{stem}_diff.csv", index=False)
    df.to_csv(OUT / f"{stem}_people.csv.gz", index=False)
    print(stats[stats.metric == "F1"].round(3).to_string(index=False))


def hints(d):
    rows, store, audit = [], {}, []
    for h in FOLDS:
        store[h] = np.full((len(d), 5), np.nan, dtype="float32")
    for held in combinations(FOLDS, 2):
        ix, members, combo = member_probs(d, held)
        predictions = {}
        for s in SEEDS:
            with np.load(CE / f"pair{held[0]}{held[1]}_{s}.npz") as data:
                np.testing.assert_array_equal(data["index"], ix)
                predictions[s] = data["logits"].argmax(1)
        for h, v in (held, held[::-1]):
            take = d.fold.to_numpy()[ix] == v
            i = ix[take]
            assert np.isnan(store[h][i]).all()
            store[h][i] = combo[take]
            fit = d[~d.fold.isin(held)]
            audit.append((h, v, len(fit), len(i), " ".join(map(str, sorted(fit.person.unique())))))
            collect(rows, d, h, "deep", 0, i, combo[take].argmax(1))
            for s, p in zip(MEMBERS, members):
                collect(rows, d, h, "member", s, i, p[take].argmax(1))
            for s, p in predictions.items():
                collect(rows, d, h, "CE24", s, i, p[take])
    with np.load(TREE / "targets.npz") as tree:
        for h in FOLDS:
            keep = d.fold.to_numpy() != h
            assert np.isnan(store[h][~keep]).all() and np.isfinite(store[h][keep]).all()
            store[h] = store[h][keep]
            assert store[h].min() > 0
            np.testing.assert_allclose(store[h].sum(1), 1, rtol=0, atol=2e-7)
            collect(rows, d, h, "tree", 0, np.flatnonzero(keep), tree[f"E{h}"].argmax(1))
            for s in ce.SEEDS:
                with np.load(TREE / f"fold{h}_{s}/predictions.npz") as pred:
                    collect(rows, d, -1, "CE36", s, np.flatnonzero(~keep), pred["common_base_CE"])
    df = pd.DataFrame(rows, columns=["h", "v", "person", "arm", "seed", "n", *FIELDS])
    orig = pd.read_csv(TREE / "scores.csv.gz").query(
        "arm=='CE' and width=='base' and stop=='common' and view=='external'"
    )
    old = orig.set_index(["person", "seed"]).F1.sort_index()
    new = df.query("arm=='CE36'").set_index(["person", "seed"]).F1.sort_index()
    assert old.index.equals(new.index)
    np.testing.assert_allclose(old, new, atol=1e-9, rtol=0)
    confirm = pd.read_csv(CE / "replay.csv")
    assert len(confirm) == 432 and len(df) == 48 * (3 * 8 + 6)
    np.savez_compressed(OUT / "deep_targets.npz", **{f"E{h}": store[h] for h in FOLDS})
    pd.DataFrame(audit, columns="outer scored fit_n score_n fitted_people".split()).to_csv(
        OUT / "teacher_ledger.csv", index=False
    )
    summary(df, [("deep", "CE24"), ("deep", "CE36"), ("deep", "tree"), ("member", "CE24")], "hint")


def reference(d):
    test = pd.read_csv(BASE / "evaluation.csv.gz")
    rows = []
    with np.load(BASE / "ref_acc.npz") as old:
        valid = old["valid"]
        tree = old["reference"]
    ref = np.full(tree.shape, np.nan, dtype="float32")
    assert valid.sum() == 21268
    for h in FOLDS:
        k = (test.fold == h).to_numpy()
        use = valid[k]
        ix = np.flatnonzero(k & valid)
        _, _, ref[ix] = member_probs(d, (h,), ix)
        for tag, scores in [("deep", ref), ("tree", tree)]:
            collect(rows, test, h, tag, 0, ix, scores[ix].argmax(1))
        for seed in ce.SEEDS:
            with np.load(BASE / f"fold{h}_{seed}/scores.npz") as pred:
                collect(rows, test, h, "CE36", seed, ix, pred["CE"][use].argmax(1))
    assert np.isfinite(ref[valid]).all() and np.isnan(ref[~valid]).all()
    np.savez_compressed(OUT / "deep_reference.npz", valid=valid, reference=ref)
    df = pd.DataFrame(rows, columns=["h", "v", "person", "arm", "seed", "n", *FIELDS])
    summary(df, [("deep", "CE36"), ("deep", "tree")], "reference")


if __name__ == "__main__":
    d = pd.read_csv(BASE / "train.csv.gz")
    if "ref" not in sys.argv:
        hints(d)
    if "hints" not in sys.argv:
        reference(d)
