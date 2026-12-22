"""Additional inner teachers needed only to choose a checkpoint within each outer training fold."""
from itertools import combinations
from time import perf_counter

from teacher_quality import member_probs, collect, FIELDS
from deep_fit import OUT, TEACH, MEMBERS, ce, torch, np, pd, fit, inputs, FOLDS
from target_groups import group_targets
from replay import project

DEST = OUT / "selection"
CANDIDATES = ("CE",) + tuple(a + str(t) for t in (25, 50) for a in ("G", "U", "PG", "E"))
POINTS = (150, 300, 450, 600)


def inner(d, six):
    start = perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    raw = torch.from_numpy(six.transpose(0, 2, 1).copy()).cuda()
    store = {held: np.full((len(d), 5), np.nan, dtype="float32") for held in combinations(FOLDS, 2)}
    logs, people = [], []
    for excluded in combinations(FOLDS, 3):
        key = "".join(map(str, excluded))
        for member in MEMBERS:
            path = TEACH / f"held{key}_{member}.csv"
            if path.is_file():
                df = pd.read_csv(path, dtype={"held": str})
            else:
                df = fit(d, raw, excluded, member)
            logs.append(df)
            print("inner teacher", key, member, int(perf_counter() - start), "s", flush=True)
        ix, _, p = member_probs(d, excluded)
        for j in excluded:
            held = tuple(k for k in excluded if k != j)
            mask = d.fold.to_numpy()[ix] == j
            i = ix[mask]
            assert np.isnan(store[held][i]).all()
            store[held][i] = p[mask]
            collect(people, d, "".join(map(str, held)), "inner", 0, i, p[mask].argmax(1))
    pd.concat(logs, ignore_index=True).to_csv(DEST / "inner_teacher_curves.csv", index=False)
    hint = pd.DataFrame(people, columns=["excluded", "v", "person", "arm", "seed", "n", *FIELDS])
    hint.to_csv(DEST / "inner_hints.csv", index=False)
    print(hint[FIELDS].mean().round(3))
    return store


def save_targets(d, held, e):
    key = "".join(map(str, held))
    t = d[~d.fold.isin(held)].reset_index(drop=True)
    g, u, _ = group_targets(t, e)
    pg = project(e.astype(float), g, t)
    q = {a: p.astype("float32") for a, p in {"G": g, "U": u, "E": e, "PG": pg}.items()}
    i = np.arange(len(t)), t.y.to_numpy()
    for v in q.values():
        np.testing.assert_array_equal(v[i], e[i])
        assert v.min() > 0 and abs(v.sum(1, dtype=float) - 1).max() < 2e-7
    for _, part in t.groupby(["person", "y"]):
        err = (e.astype(float) - q["PG"] - u + g)[part.index].mean(0)
        assert abs(err).max() < 2e-7
    if len(held) == 1:
        with np.load(OUT / f"targets/deep{key}.npz") as prev:
            np.testing.assert_array_equal(q["G"], prev["G"])
    np.savez_compressed(DEST / f"targets{key}.npz", **q, person=t.person, y=t.y)


def main():
    DEST.mkdir(exist_ok=True)
    d, _, six, _, _, _ = inputs("WISDM")
    store = inner(d, six)
    for held, arr in store.items():
        use = ~d.fold.isin(held)
        assert np.isfinite(arr[use]).all() and np.isnan(arr[~use]).all()
        save_targets(d, held, arr[use])
    with np.load(OUT / "deep_targets.npz") as ref:
        for h in FOLDS:
            save_targets(d, (h,), ref[f"E{h}"])


if __name__ == "__main__":
    main()
