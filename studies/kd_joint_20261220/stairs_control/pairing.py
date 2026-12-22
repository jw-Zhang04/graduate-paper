"""Break person correspondence while preserving each output's group mean and second moments."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from time import perf_counter

from student import OUT, BASE, ce, FOLDS, pd, np, torch, batch, advance, data_args, logits
from run_stairs import DATA, USE, folder
from stair_effects import describe, measurements

import sys

FIXED = "fixed" in sys.argv[1:]
SOURCE = "F" if FIXED else "O"
DEST = OUT / ("fixed_correspondence" if FIXED else "correspondence")
DRAWS = range(3)


def alternatives(t, q, h, seed, draw):
    center = q["G"].numpy().astype(float)
    delta = q[SOURCE].numpy().astype(float) - center
    truth = t.y.to_numpy()
    w = ce.weights(t.person.to_numpy(), truth, 5)
    w /= w.sum()
    real, moved = center.copy(), center.copy()
    ledger = []
    for v, score in t.groupby("fold"):
        people = np.sort(score.person.unique())
        rng = np.random.default_rng([221225, h, v, seed, draw])
        donor = rng.permutation(len(people))
        while (donor == np.arange(len(people))).any():
            donor = rng.permutation(len(people))
        for y, g in score.groupby("y"):
            if y == 2:
                continue
            i = g.index
            row = np.searchsorted(people, g.person.to_numpy())
            base = center[i]
            d = delta[i]
            free = np.arange(5) != y
            if FIXED:
                free[2] = False
            r = base[:, free].sum(1) if FIXED else 1 - base[:, y]
            a = np.bincount(row, weights=w[i] * r * r)
            b = np.bincount(row, weights=w[i] * r)
            c = np.zeros((len(people), 5))
            np.add.at(c, row, w[i, None] * d)
            c /= b[:, None]
            # Remove float32 residuals in the probability simplex and weighted mean.
            c[:, free] -= c.sum(1, keepdims=True) / free.sum()
            c -= np.average(c, weights=b, axis=0)
            assert abs(c[row] * r[:, None] - d).max() < 2e-7
            norm = b / np.sqrt(a)
            norm /= np.linalg.norm(norm)
            old = norm[donor]
            skew = np.outer(norm, old) - np.outer(old, norm)
            rot = np.eye(len(norm)) + skew + (skew @ skew) / (1 + old @ norm)
            np.testing.assert_allclose(rot @ old, norm, atol=1e-12)
            np.testing.assert_allclose(rot.T @ rot, np.eye(len(norm)), atol=1e-12)
            x = (c * np.sqrt(a)[:, None])[donor]
            new = (rot @ x) / np.sqrt(a)[:, None]
            assigned = r[:, None] * new[row]
            shrink = min(1.0, 0.99 / np.max(-assigned / base))
            real[i] += shrink * d
            moved[i] += shrink * assigned
            # The two interventions entering training are float32. Check them after rounding.
            l = real[i].astype("float32").astype(float) - base
            m = moved[i].astype("float32").astype(float) - base

            def gram(s):
                return (s * w[i, None]).T @ s

            discrepancy = abs(gram(l) - gram(m)).max() / w[i].sum()
            assert discrepancy < 2e-7
            assert max(abs(w[i] @ v0).max() for v0 in (l, m)) / w[i].sum() < 1e-7
            corr = np.sum(w[i, None] * l * m) / np.sqrt(np.trace(gram(l)) * np.trace(gram(m)))
            ledger.append(
                [
                    v,
                    y,
                    shrink,
                    np.trace(gram(d)),
                    np.trace(gram(l)),
                    np.trace(gram(m)),
                    gram(l)[2, 2],
                    gram(m)[2, 2],
                    discrepancy,
                    corr,
                    " ".join(map(str, people[donor])),
                ]
            )
    ix = np.arange(len(t)), truth
    both = []
    for arm in (real, moved):
        q0 = arm.astype("float32")
        assert q0.min() > 0 and abs(q0.sum(1, dtype=float) - 1).max() < 2e-7
        np.testing.assert_array_equal(q0[ix], center[ix])
        np.testing.assert_array_equal(q0[truth == 2], center[truth == 2])
        if FIXED:
            np.testing.assert_array_equal(q0[:, 2], center[:, 2])
        both.append(torch.from_numpy(q0))
    return *both, ledger


def fit(job):
    teacher, h, s = job
    key = f"fold{h}_{s}"
    path = DEST / teacher / key
    if path.with_suffix(".csv").is_file():
        assert path.with_suffix(".npz").is_file()
        return key
    with np.load(DATA / f"{teacher}{h}.npz") as f:
        q = {a: torch.from_numpy(f[a]) for a in ("G", "P", SOURCE)}
    d = pd.read_csv(BASE / "train.csv.gz")
    t = d[d.fold != h].reset_index(drop=True)
    raw, _, _, fold, meta, test = ce.train.tensors
    ty, tu, tf = meta["eval"]
    stage, stream = batch((h,), s)
    advance(stage, stream, 300, (q["P"], q["G"]))
    prev = folder(teacher, 50) / key
    old = torch.load(prev.with_suffix(".pt"), map_location="cpu", weights_only=True)["start"]
    assert all(torch.equal(x, old[k]) for k, x in stage[0].state_dict().items())
    pred, book, states = {}, [], {}
    with np.load(prev.with_suffix(".npz")) as data:
        orig = data[SOURCE]
    for draw in DRAWS:
        true, shuffled, log = alternatives(t, q, h, s, draw)
        book.extend([teacher, h, s, draw, *row] for row in log)
        for arm, body in [("real", true), ("shuffle", shuffled)]:
            tag = f"{arm}{draw}"
            if torch.equal(body, q[SOURCE]):
                pred[tag] = orig
                states[tag] = SOURCE
            else:
                branch = deepcopy(stage)
                advance(branch, stream, 600, (body, q["G"]))
                pred[tag] = logits(branch[0], test[tf == h])
                states[tag] = branch[0].state_dict()
    torch.save(states, path.with_suffix(".pt"))
    np.savez_compressed(path.with_suffix(".npz"), **pred)
    cols = "teacher h seed draw v y scale raw real moved real_stair moved_stair max_error cosine donors"
    pd.DataFrame(book, columns=cols.split()).to_csv(path.with_suffix(".csv"), index=False)
    return key


def summarize(teachers=USE):
    test = pd.read_csv(BASE / "evaluation.csv.gz")
    people, details = [], []
    for teacher in teachers:
        for h in FOLDS:
            index = test[test.fold == h].reset_index(drop=True)
            for s in ce.SEEDS:
                name = f"fold{h}_{s}"
                details.append(pd.read_csv(DEST / teacher / (name + ".csv")))
                with np.load(folder(teacher, 50) / (name + ".npz")) as ref:
                    anchor = ref["G"].argmax(1)
                with np.load(DEST / teacher / (name + ".npz")) as data:
                    pred = {k: data[k].argmax(1) for k in data}
                for draw in DRAWS:
                    for arm, p in (
                        ("real", pred[f"real{draw}"]),
                        ("shuffle", pred[f"shuffle{draw}"]),
                        ("G", anchor),
                    ):
                        for u, g in index.groupby("person"):
                            m = measurements(g.y.to_numpy(), p[g.index])
                            people.append((teacher, h, u, s, draw, arm, m[0], m[3], m[7], m[8]))
    ledger = pd.concat(details, ignore_index=True)
    assert len(ledger) == len(teachers) * 24 * 3 * 12
    t = pd.DataFrame(
        people, columns="teacher h person seed draw arm F1 stairs stairs_walk stairs_jog".split()
    )
    stats = []
    for teacher, group in t.groupby("teacher"):
        # Repeated permutations are paired within one training seed.
        x = group.groupby(["h", "person", "seed", "arm"])[
            ["F1", "stairs", "stairs_walk", "stairs_jog"]
        ].mean()
        for pair in ("real-shuffle", "real-G", "shuffle-G"):
            a, b = pair.split("-")
            diff = x.xs(a, level="arm") - x.xs(b, level="arm")
            stats.extend(
                describe(diff[metric], teacher=teacher, pair=pair, metric=metric) for metric in diff
            )
    result = pd.DataFrame(stats)
    name = "" if len(teachers) == 2 else teachers[0] + "/"
    result.to_csv(DEST / (name + "contrasts.csv"), index=False)
    ledger.to_csv(DEST / (name + "moment_checks.csv.gz"), index=False)
    t.to_csv(DEST / (name + "people.csv.gz"), index=False)
    print(
        result.query("metric in ['stairs','F1']")[
            ["teacher", "pair", "metric", "mean", "low", "high", "up", "down", "folds_down", "seeds_down"]
        ]
        .round(4)
        .to_string(index=False)
    )
    for teacher, part in ledger.groupby("teacher"):
        print(
            teacher,
            "retained distance",
            np.sqrt(part.real.sum() / part.raw.sum()),
            "weighted cosine",
            np.average(part.cosine, weights=part.real),
            "maximum moment error",
            part.max_error.max(),
        )


def check():
    d = pd.read_csv(BASE / "train.csv.gz")
    for teacher in USE:
        h = 0
        with np.load(DATA / f"{teacher}{h}.npz") as f:
            q = {a: torch.from_numpy(f[a]) for a in ("G", "P", SOURCE)}
        for s in ce.SEEDS:
            for j in DRAWS:
                a, b, log = alternatives(d[d.fold != h].reset_index(drop=True), q, h, s, j)
                assert not torch.equal(a, b)
        print(teacher, "one fold verified")


def run():
    start = perf_counter()
    tasks = []
    for teacher in USE:
        (DEST / teacher).mkdir(parents=True, exist_ok=True)
        tasks.extend((teacher, h, s) for s in ce.SEEDS for h in FOLDS)
    args = data_args({})
    with ProcessPoolExecutor(5 if FIXED else 6, initializer=ce.init_workers, initargs=args) as pool:
        for j, tag in enumerate(pool.map(fit, tasks), 1):
            if j == 1 or j % 4 == 0:
                print("paired", j, "/", len(tasks), tag, round(perf_counter() - start, 1), "s", flush=True)
    summarize()


if __name__ == "__main__":
    if "check" in sys.argv[1:]:
        check()
    elif "score" in sys.argv[1:]:
        summarize()
    else:
        run()
