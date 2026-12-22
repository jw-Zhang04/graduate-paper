"""Read points for the four original supervision conditions, with no access to their held-out fold."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import combinations
from time import perf_counter

from student import BASE, FOLDS, SEEDS, fresh, batch, data_args, advance, scores, ce, logits, np, pd, torch
from inner_teacher import DEST, CANDIDATES, POINTS

KEYS = ["h", "v", "person", "seed", "arm", "step"]
VALUES = ["n", "F1", "NLL", "acc"]
RAW = DEST / "outer"
INNER = DEST / "inner"


def fit(job):
    held, s, stops = job
    inner = len(held) == 2
    key = "".join(map(str, held))
    result = (INNER if inner else RAW) / f"fold{key}_{s}"
    if inner and result.with_suffix(".csv").is_file():
        return pd.read_csv(result.with_suffix(".csv"))
    if not inner and result.with_suffix(".npz").is_file():
        assert result.with_suffix(".pt").is_file()
        with np.load(result.with_suffix(".npz")) as old:
            assert list(old["readouts"]) == [stops[a] for a in CANDIDATES]
        return result.name
    raw, y, people, fold, meta, test = ce.train.tensors
    ty, tu, tf = meta["eval"]
    fit_mask = ~np.isin(fold, held)
    with np.load(DEST / f"targets{key}.npz") as f:
        np.testing.assert_array_equal(f["person"], people[fit_mask])
        np.testing.assert_array_equal(f["y"], y[fit_mask].numpy())
        q = {a: torch.from_numpy(f[a]) for a in ("G", "U", "E", "PG")}
    initial, stream = batch(held, s)
    tag = 10 + 10 * held[0] + held[1] if inner else held[0]
    rows, states, pred = [], {}, {}
    for arm in CANDIDATES:
        # Recreate the optimizer wrapper at step 0. Only the midpoint experiment copies a running optimizer.
        trio = initial if arm == "CE" else fresh(tag, s)
        net = trio[0]
        if arm == "CE":
            soft, alpha = None, 0.0
        else:
            a = arm[:-2]
            soft = (q[a], q[a])
            alpha = int(arm[-2:]) / 100
        # No test readouts at unselected intermediate steps.
        steps = POINTS if inner else sorted({stops[arm], 600})
        for t in steps:
            advance(trio, stream, t, soft, alpha)
            if inner:
                for h, v in (held, held[::-1]):
                    which = tf == v
                    for u, n, f1, nll, acc in scores(logits(net, test[which]), ty[which], tu[which]):
                        rows.append((h, v, u, s, arm, t, n, f1, nll, acc))
            else:
                name = arm + "_" + str(t)
                states[name] = deepcopy(net.state_dict())
                pred[name] = logits(net, test[tf == held[0]])
                if t == 600:
                    pred[arm + "_train"] = logits(net, raw[fit_mask])
                    if arm == "CE":
                        with np.load(BASE / result.name / "scores.npz") as old:
                            np.testing.assert_array_equal(pred[name], old[arm])
    if inner:
        df = pd.DataFrame(rows, columns=KEYS + VALUES)
        df.to_csv(result.with_suffix(".csv"), index=False)
        return df
    torch.save(states, result.with_suffix(".pt"))
    np.savez_compressed(result.with_suffix(".npz"), **pred, readouts=[stops[a] for a in CANDIDATES])
    return result.name


def choose(val):
    assert len(val) == 6 * 3 * 24 * len(CANDIDATES) * len(POINTS)
    assert not val.duplicated(KEYS).any() and (val.h != val.v).all()
    assert val.groupby(["h", "arm", "step"]).person.nunique().eq(36).all()
    old = pd.read_csv(BASE / "inner.csv.gz").query("arm=='CE'").set_index(KEYS).sort_index()
    chk = val.query("arm=='CE' and step==600").set_index(KEYS).sort_index()
    assert chk.index.equals(old.index)
    np.testing.assert_allclose(chk[VALUES], old[VALUES], atol=1e-9, rtol=0)
    val.to_csv(DEST / "validation.csv.gz", index=False)
    curve = val.groupby(["h", "arm", "step"], as_index=False)[["F1", "NLL"]].mean()
    curve.to_csv(DEST / "curves.csv", index=False)
    rank = curve.sort_values(["h", "arm", "F1", "NLL", "step"], ascending=[True, True, False, True, True])
    winners = rank.drop_duplicates(["h", "arm"])
    winners.to_csv(DEST / "selected.csv", index=False)
    locked = pd.read_csv(DEST / "selected.csv").pivot(index="h", columns="arm", values="step")
    assert locked.shape == (4, len(CANDIDATES))
    print("locked validation choices", flush=True)
    print(locked.to_string(), flush=True)
    return locked


def main():
    start = perf_counter()
    for path in (INNER, RAW):
        path.mkdir(exist_ok=True)
    args = data_args({})
    jobs = [(held, s, None) for held in combinations(FOLDS, 2) for s in SEEDS]
    with ProcessPoolExecutor(7, initializer=ce.init_workers, initargs=args) as pool:
        parts = []
        for j, sub in enumerate(pool.map(fit, jobs), 1):
            parts.append(sub)
            print("inner", j, "/", len(jobs), round(perf_counter() - start, 1), "s", flush=True)
        decisions = choose(pd.concat(parts, ignore_index=True))
        jobs = [((h,), s, decisions.loc[h].to_dict()) for s in ce.SEEDS for h in FOLDS]
        for j, name in enumerate(pool.map(fit, jobs), 1):
            print("outer", j, "/", len(jobs), name, round(perf_counter() - start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
