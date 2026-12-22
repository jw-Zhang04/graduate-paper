"""Read-only analysis of fixed endpoints. Participants and paired seeds are the resampling units."""
from functools import lru_cache
import sys
from student import OUT, ORIG, BASE, FOLDS, ce, pd, np
from run_stairs import ARMS, USE, WEIGHTS, folder, DATA
from teacher_quality import FIELDS, measurements
from scipy.special import log_softmax

INDEX = ["h", "person", "seed"]
METRICS = FIELDS + ["stair_margin", "KL", "F1_matched"]
PAIRS = ("O-G", "F-G", "R-F", "R-G", "A-G", "O-A", "O-F", "G-CE", "O-CE")
SEEDS = ce.SEEDS


@lru_cache(None)
def boot(n, m):
    rng = np.random.default_rng(22122026)

    def weight(count):
        return rng.multinomial(count, np.full(count, 1 / count), size=25000) / count

    return weight(n), weight(m)


def describe(x, **tag):
    wide = x.unstack("seed")
    assert np.isfinite(wide.to_numpy()).all()
    w, s = boot(*wide.shape)
    lo, hi = np.percentile(((w @ wide.to_numpy()) * s).sum(1), [2.5, 97.5])
    u = wide.mean(1)
    info = dict(
        **tag,
        mean=u.mean(),
        low=lo,
        high=hi,
        median=u.median(),
        people=len(u),
        up=(u > 1e-9).sum(),
        down=(u < -1e-9).sum(),
        same=(abs(u) <= 1e-9).sum(),
        seeds_up=(wide.mean() > 1e-9).sum(),
        seeds_down=(wide.mean() < -1e-9).sum(),
    )
    if "h" in u.index.names:
        fold = u.groupby("h").mean()
        info.update(
            folds_up=(fold > 1e-9).sum(),
            folds_down=(fold < -1e-9).sum(),
            **{f"fold{k}": v for k, v in fold.items()},
        )
    return info


def diffs(t, pairs, fields, **tag):
    table = t.set_index(INDEX + ["arm"]).sort_index()[fields]
    rows = []
    for pair in pairs:
        a, b = pair.split("-")
        delta = table.xs(a, level="arm") - table.xs(b, level="arm")
        for metric in fields:
            rows.append(describe(delta[metric], pair=pair, metric=metric, **tag))
    return pd.DataFrame(rows)


def decision(z, y, ref, valid):
    p = z.argmax(1)
    margin = (z[y == 2, 2] - np.delete(z[y == 2], 2, axis=1).max(1)).mean()
    r = ref[valid].astype(float)
    r /= r.sum(1, keepdims=True)
    kl = (r * (np.log(r) - log_softmax(z[valid].astype(float) / 2, axis=1))).sum(1)
    return [
        *measurements(y, p),
        margin,
        np.mean([kl[y[valid] == a].mean() for a in range(5)]),
        measurements(y[valid], p[valid])[0],
    ]


def events(y, a, b):
    ok, old = a == y, b == y
    plus, minus = ok & ~old, ~ok & old
    st = y == 2
    return [
        plus.sum(),
        minus.sum(),
        (st & plus).sum(),
        (st & minus).sum(),
        (st & (a == 0)).sum() - (st & (b == 0)).sum(),
        (st & (a == 1)).sum() - (st & (b == 1)).sum(),
        st.sum(),
    ]


def evaluate(teacher, weight):
    results = folder(teacher, weight)
    train = pd.read_csv(BASE / "train.csv.gz")
    test = pd.read_csv(BASE / "evaluation.csv.gz")
    rows, flow, fits = [], [], []
    reference = BASE / "ref_acc.npz" if teacher == "tree" else OUT / "deep_reference.npz"
    with np.load(reference) as r:
        ref, valid = r["reference"], r["valid"]
    assert valid.sum() == 21268
    for h in FOLDS:
        use = test.fold.to_numpy() == h
        part = test[use].reset_index(drop=True)
        y = part.y.to_numpy()
        d = train[train.fold != h]
        w = ce.weights(d.person.to_numpy(), d.y.to_numpy(), 5)
        w = w / w.sum()
        ix = np.arange(len(d)), d.y.to_numpy()
        with np.load(DATA / f"{teacher}{h}.npz") as target:
            q = {arm: target[arm].astype(float) for arm in ARMS}
        for seed in SEEDS:
            name = f"fold{h}_{seed}"
            with np.load(BASE / name / "scores.npz") as ce_data:
                scores = {"CE": ce_data["CE"].astype(float)}
            with np.load(results / (name + ".npz")) as run:
                np.testing.assert_array_equal(run["held_index"], np.flatnonzero(use))
                np.testing.assert_array_equal(run["fit_index"], d.index)
                z0 = run["G_train"].astype(float)
                for arm in ARMS:
                    scores[arm] = run[arm].astype(float)
                    z = run[arm + "_train"].astype(float)
                    delta = q[arm] - q["G"]
                    reward = (weight / 100) * 2 * (w @ np.sum(delta * (z - z0), axis=1))
                    # This measures the fixed endpoints, not the result of retraining with a term removed.
                    cost = w @ (log_softmax(z0, axis=1)[ix] - log_softmax(z, axis=1)[ix])
                    dist = np.linalg.norm(run[arm + "_grad"].astype(float))
                    fits.append((h, seed, arm, dist, reward, cost))
            for person, group in part.groupby("person"):
                i = group.index
                for arm, z in scores.items():
                    row = decision(z[i], y[i], ref[use][i], valid[use][i])
                    rows.append((h, person, seed, arm, *row))
                p = {k: v[i].argmax(1) for k, v in scores.items()}
                for pair in PAIRS:
                    a, b = pair.split("-")
                    flow.append((h, person, seed, pair, *events(y[i], p[a], p[b])))
    t = pd.DataFrame(rows, columns=INDEX + ["arm", *METRICS])
    assert len(t) == 48 * 6 * 6 and not t.duplicated(INDEX + ["arm"]).any()
    if teacher == "tree" and weight == 50:
        prior = pd.read_csv(ORIG / "source_people.csv.gz").query("arm in ['O','G']")
        key = INDEX + ["arm"]
        baseline = prior.set_index(key).sort_index()
        current = t[t.arm.isin(["O", "G"])].set_index(key).sort_index()
        assert baseline.index.equals(current.index)
        np.testing.assert_allclose(
            current[["F1", "stairs", "stairs_walk", "stairs_jog"]],
            baseline[["F1", "stairs_recall", "stairs_walk", "stairs_jog"]],
            rtol=0,
            atol=1e-9,
        )
    d = t.groupby("arm")[METRICS].mean()
    ev = pd.DataFrame(
        flow,
        columns=INDEX
        + ["pair"]
        + "fix harm stair_fix stair_harm stair_to_walk stair_to_jog stair_n".split(),
    )
    c = ev.groupby("pair")[ev.columns[4:]].sum()
    audit = pd.DataFrame(fits, columns="h seed arm first_body_grad_diff reward train_hard_ce_cost".split())
    summary = diffs(t, PAIRS, METRICS, teacher=teacher, weight=weight)
    for pair in PAIRS:
        sub = ev[ev.pair == pair]
        diff = 100 * ((sub.stair_fix - sub.stair_harm) / sub.stair_n).mean()
        np.testing.assert_allclose(
            diff, summary[(summary.pair == pair) & (summary.metric == "stairs")]["mean"].item(), atol=1e-10
        )
    t.to_csv(results / "people.csv.gz", index=False)
    d.to_csv(results / "levels.csv")
    audit.to_csv(results / "response.csv", index=False)
    ev.to_csv(results / "by_person_events.csv.gz", index=False)
    c.to_csv(results / "events.csv")
    summary.to_csv(results / "contrasts.csv", index=False)
    print(teacher, weight)
    print(d[["F1", "stairs", "stairs_walk", "stairs_jog", "KL"]].round(4).to_string())
    print(
        summary.query("metric=='stairs'")[
            ["pair", "mean", "low", "high", "up", "down", "folds_down", "seeds_down"]
        ]
        .round(3)
        .to_string(index=False)
    )
    return t


def interactions():
    rows = []
    xs = {}
    for teacher in USE:
        for weight in WEIGHTS:
            t = (
                pd.read_csv(folder(teacher, weight) / "people.csv.gz")
                .set_index(INDEX + ["arm"])
                .sort_index()
            )
            for pair in PAIRS[:7]:
                a, b = pair.split("-")
                xs[teacher, weight, pair] = t.xs(a, level="arm") - t.xs(b, level="arm")
    for pair in PAIRS[:7]:
        for key in (*WEIGHTS, *USE):
            if key in WEIGHTS:
                delta = xs["deep", key, pair] - xs["tree", key, pair]
                compare = "deep-tree"
            else:
                delta = xs[key, 50, pair] - xs[key, 25, pair]
                compare = "50-25"
            for metric in ("stairs", "F1", "stairs_walk", "stairs_jog"):
                rows.append(describe(delta[metric], pair=pair, compare=compare, held=key, metric=metric))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "interaction.csv", index=False)
    print(
        out.query("metric=='stairs' and pair in ['O-G','F-G','A-G']")[
            ["compare", "held", "pair", "mean", "low", "high"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        evaluate(sys.argv[1], int(sys.argv[2]))
    elif len(sys.argv) == 1:
        for teacher in USE:
            for weight in WEIGHTS:
                evaluate(teacher, weight)
        interactions()
    elif sys.argv[1] == "interactions":
        interactions()
