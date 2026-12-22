"""Separate the stair probability from the conditional ratios of three free outputs."""
from student import BASE, ORIG, OUT, FOLDS, pd, np, ce
from run_selection import teacher_dir

STAIR = 2
DATA = OUT / "targets"


def balance(prob, mass, cols, w):
    # Multiplicative balancing retains between-row differences of log probability ratios.
    x = prob.copy()
    x *= (mass / x.sum(1))[:, None]
    for _ in range(300):
        x *= cols / (w @ x)
        x *= (mass / x.sum(1))[:, None]
        if abs(w @ x - cols).max() / w.sum() < 1e-12:
            return x
    raise ArithmeticError("Free columns did not converge")


def group_targets(t, e):
    # Same two pooling operations as review_1785bd2/replay.py, without the unrelated projections.
    e = e.astype(float)
    y = t.y.to_numpy()
    ix = np.arange(len(t)), y
    w = ce.weights(t.person.to_numpy(), y, 5)
    assert e.shape == (len(t), 5) and e.min() > 0

    def pool(key):
        group = t.groupby([key, "y"]).ngroup().to_numpy()
        sums = np.zeros((group.max() + 1, 5))
        np.add.at(sums, group, e * w[:, None])
        q = sums[group]
        q[ix] = 0
        q *= ((1 - e[ix]) / q.sum(1))[:, None]
        q[ix] = e[ix]
        return q.astype("float32").astype(float)

    return pool("fold"), pool("person"), w / w.sum()


def construct(t, e, teacher, h, check=None):
    center, person, weights = group_targets(t, e)
    d = person - center
    q = {arm: center.copy() for arm in "GPOFAR"}
    rows = []
    for (v, y), g in t.groupby(["fold", "y"]):
        i = g.index
        w, base = weights[i], center[i]
        scale = 0.99 / max(1.0, (d[i] / base).max())
        change = scale * d[i]
        p = base + change
        q["P"][i] = p

        def sq(delta):
            return w @ np.square(delta).sum(1)

        if check is not None:
            rec = check.loc[(h, v, y)]
            np.testing.assert_allclose(scale, rec.scale, atol=1e-12, rtol=0)
            np.testing.assert_allclose(sq(change), rec.scaled_sq, atol=1e-12, rtol=0)
        if y != STAIR:
            other = [k for k in range(5) if k not in (y, STAIR)]
            cols = np.ix_(i, other)
            free = base[:, other]
            q["O"][i] = p
            q["F"][cols] = balance(p[:, other], free.sum(1), w @ free, w)
            q["A"][i, STAIR] = p[:, STAIR]
            q["A"][cols] = free * (1 - (change[:, STAIR] / free.sum(1)))[:, None]
            ratio = np.sqrt(sq(q["F"][i] - base) / sq(change))
            q["R"][i] = base + min(1.0, ratio) * change
            if ratio > 1:
                if "M" not in q:
                    q["M"] = q["F"].copy()
                q["M"][i] = base + (q["F"][i] - base) / ratio
            elif "M" in q:
                q["M"][i] = q["F"][i]
            # q[A] keeps the G free proportions, q[F] retains P log-odds differences up to group constants.
            assert (
                np.max(
                    np.ptp(
                        np.log(q["F"][cols] / p[:, other]) - np.log(q["F"][cols] / p[:, other])[:, 0:1],
                        axis=0,
                    )
                )
                < 1e-9
            )
            assert np.ptp(q["A"][cols] / free, axis=1).max() < 1e-10
        else:
            ratio = 0.0
        for a in "GPOFAR":
            b = q[a][i].astype("float32").astype(float)
            assert b.min() > 0 and abs(b.sum(1) - 1).max() < 2e-7
            assert abs(w @ (b - base) / w.sum()).max() < 1e-7
            np.testing.assert_array_equal(b[:, y], base[:, y])
            rows.append(
                (
                    teacher,
                    h,
                    v,
                    y,
                    a,
                    len(i),
                    scale,
                    ratio,
                    sq(d[i]),
                    sq(b - base),
                    w @ np.square(b[:, STAIR] - base[:, STAIR]),
                    w.sum(),
                )
            )
        if y != STAIR:
            matched = q.get("M", q["F"])
            np.testing.assert_allclose(sq(matched[i] - base), sq(q["R"][i] - base), atol=1e-15, rtol=1e-7)
    q = {a: b.astype("float32") for a, b in q.items()}
    stairs = t.y.to_numpy() == STAIR
    for a in q:
        if a != "P":
            np.testing.assert_array_equal(q[a][stairs], q["G"][stairs])
        if a in ("F", "M"):
            np.testing.assert_array_equal(q[a][:, STAIR], q["G"][:, STAIR])
    np.testing.assert_array_equal(q["A"][:, STAIR], q["O"][:, STAIR])
    return q, rows


def main(teacher):
    DATA.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(BASE / "train.csv.gz")
    tree = teacher == "tree"
    target = teacher_dir("WISDM") / "targets.npz" if tree else OUT / "deep_targets.npz"
    ledger = pd.read_csv(ORIG / "targets.csv").set_index(["h", "scoring_fold", "action"]) if tree else None
    rows = []
    with np.load(target) as archive:
        for h in FOLDS:
            t = d[d.fold != h].reset_index(drop=True)
            q, log = construct(t, archive[f"E{h}"], teacher, h, ledger)
            rows.extend(log)
            np.savez_compressed(DATA / f"{teacher}{h}.npz", **q)
            print(teacher, h, "arms", list(q))
    cols = "teacher h scoring_fold action arm n scale ratio unscaled_sq sq stairs_sq weight".split()
    frame = pd.DataFrame(rows, columns=cols)
    frame.to_csv(DATA / f"{teacher}.csv", index=False)
    non = frame[frame.action != STAIR].groupby("arm")[["sq", "stairs_sq", "unscaled_sq", "weight"]].sum()
    non["rms"] = np.sqrt(non.sq / non.weight)
    non["rel"] = np.sqrt(non.sq / non.loc["O", "sq"])
    print(non.to_string())
    print("range", frame.loc[frame.action != STAIR, "ratio"].agg(["min", "max"]).to_dict())


if __name__ == "__main__":
    import sys

    for teacher in sys.argv[1:] or ("tree", "deep"):
        assert teacher in ("tree", "deep")
        main(teacher)
