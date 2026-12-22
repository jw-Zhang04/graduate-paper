"""Compare fixed-window and synchronized-view E/PG on the original, paired GPU streams."""
from pathlib import Path
from time import perf_counter
import json
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE.parent / "assignment"))
from fit import streams, solve, Student
from design import ce, np, pd, torch, steps, source, SEEDS, FOLDS, PANELS, inputs, teacher_dir, verify_ledger
from replay import project
from model import augment
from teachers import scorer


def projection(table, e, weight):
    """Each occurrence carries 1/count of the original window in the projection."""
    y = table.y.to_numpy()
    who = table.person.to_numpy()
    k = e.shape[1]
    w = ce.weights(who, y, k)
    group = table.groupby(["fold", "y"]).ngroup().to_numpy()
    g = np.zeros((group.max() + 1, k))
    np.add.at(g, group, e * weight[:, None])
    # Each person-action must have unit total weight even under unequal exposure.
    per = table.groupby(["person", "y"]).ngroup().to_numpy()
    np.testing.assert_allclose(np.bincount(per, weights=weight), 1, atol=1e-10, rtol=0)
    g = g[group]
    ix = np.arange(len(y)), y
    g[ix] = 0
    g *= ((1.0 - e[ix].astype(float)) / g.sum(1))[:, None]
    g[ix] = e[ix]
    g = g.astype("float32").astype(float)
    # Scale rows before the existing unweighted balancing, then undo only this row factor.
    a = (weight / w)[:, None]
    q = (project(e * a, g * a, table) / a).astype("float32")
    np.testing.assert_array_equal(q[ix], e[ix])
    assert q.min() > 0 and abs(q.sum(1, dtype=float) - 1).max() < 2e-7
    deviation = np.zeros((per.max() + 1, k))
    np.add.at(deviation, per, (q - g) * weight[:, None])
    assert abs(deviation).max() < 2e-7
    return q, float(abs(deviation).max())


def transformed(raw, h, s, schedule):
    """Reproduce the student's rotation and time sampling on both raw sensor blocks."""
    init, (batch, views, _, _), _ = schedule
    batch = batch.cpu()
    a = raw[:, :, :3]
    scale = np.sqrt((a * a).mean((1, 2), keepdims=True))
    raw = torch.from_numpy(raw.transpose(0, 2, 1).copy())
    torch.manual_seed(101 * s + h)
    net = Student("motion", init.head.out_features)
    out = torch.empty((len(batch), 96, 6, 100))
    ones = torch.ones(96, net.head.in_features)
    for j, ids in enumerate(batch):
        state = torch.get_rng_state()
        out[j, :, :3] = augment(raw[ids, :3])
        torch.set_rng_state(state)
        out[j, :, 3:] = augment(raw[ids, 3:])
        net.drop(ones)
    ids = batch.numpy().ravel()
    six = out.flatten(0, 1)
    diff = (six[:, :3] / torch.from_numpy(scale[ids]) - views.cpu().flatten(0, 1)).abs().max().item()
    assert diff < 2e-5, diff
    return ids, six.transpose(1, 2).contiguous().numpy(), diff


def labels(t, old, pg, raw, evaluate, h, s, schedule):
    ids, six, error = transformed(raw, h, s, schedule)
    count = np.bincount(ids, minlength=len(t))
    assert count.min() > 0
    e = old["E"]
    w = ce.weights(t.person.to_numpy(), t.y.to_numpy(), e.shape[1])
    weight = (w / count)[ids]
    present = t.iloc[ids].reset_index(drop=True)
    sync = np.empty_like(e[ids])
    for v, g in present.groupby("fold"):
        assert v != h
        sync[g.index] = evaluate(v, six[g.index])
    del six
    if s == SEEDS[0]:
        anchor, _ = projection(present, e[ids], weight)
        np.testing.assert_allclose(anchor, pg[ids], atol=2e-7, rtol=0)
    sync_pg, gap = projection(present, sync, weight)
    q = dict(rawE=e[ids], rawPG=pg[ids], syncE=sync, syncPG=sync_pg)
    assert np.isfinite(sync).all() and sync.min() > 0
    np.testing.assert_allclose(sync.sum(1, dtype=float), 1, atol=2e-7, rtol=0)
    return q, ids, dict(view_error=error, column_error=gap, min_count=int(count.min()),
                        max_count=int(count.max()), teacher_error=evaluate.error)

def train(panel):
    ds = PANELS[panel]
    dest = OUT / panel
    dest.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    d, x, raw, test, ev, _ = inputs(ds)
    verify_ledger(d, teacher_dir(ds))

    def normalized(table, signal):
        return torch.from_numpy(ce.worker_args(table.assign(**{"eval": False}), signal, {})[0])

    acc = normalized(d, x)
    evaluation = normalized(test, ev)
    print(panel, "windows", len(d), len(test), "torch", torch.__version__, torch.cuda.get_device_name(), flush=True)
    for h in FOLDS:
        i = d.fold.to_numpy() != h
        held = test.fold.to_numpy() == h
        t = d[i].reset_index(drop=True)
        assert set(t.person).isdisjoint(test.person[held])
        ref, query = acc[i], evaluation[held].cuda()
        n = steps(ds, h)
        old = source(panel, t, h)
        pg = project(old["E"].astype(float), old["G"].astype(float), t).astype("float32")
        evaluate = scorer(panel, h, d, raw)
        for s in SEEDS:
            path = dest / f"fold{h}_{s}"
            if path.with_suffix(".json").exists():
                meta = json.loads(path.with_suffix(".json").read_text())
                assert (meta["panel"], meta["h"], meta["seed"], meta["step"]) == (panel, h, s, n)
                assert all(path.with_suffix(ext).is_file() for ext in (".pt", ".npz"))
                continue
            schedule = streams(ref, h, s, n, t.y.nunique())
            q, ids, diag = labels(t, old, pg, raw[i], evaluate, h, s, schedule)
            check = h == 0 and s == SEEDS[0]
            states, z, seen, kd = solve(ref, t, query, h, s, n, q, check, presentations=schedule)
            if panel == "deep":
                other = OUT / "WISDM" / path.name
                with np.load(other.with_suffix(".npz")) as baseline:
                    np.testing.assert_array_equal(ids, baseline["ids"])
                    z["CE"] = baseline["CE"]
                hard = {"shared_with": "WISDM"}
            else:
                sc, zc, _, hard = solve(ref, t, query, h, s, n, {"CE": None}, check, presentations=schedule)
                states.update(sc)
                z.update(zc)
            torch.save(states, path.with_suffix(".pt"))
            np.savez_compressed(path.with_suffix(".npz"), ids=ids, **z, **{"q_"+a: b for a,b in q.items()},
                                **{"train_"+a: b for a,b in seen.items()})
            record = dict(panel=panel, h=h, seed=s, step=n, train_people=sorted(map(int,t.person.unique())),
                          test_people=sorted(map(int,test.person[held].unique())), kd=kd, ce=hard, **diag)
            path.with_suffix(".json").write_text(json.dumps(record, indent=2)+"\n")
            print(panel, h, s, round(perf_counter() - start, 1), diag if s == SEEDS[0] else "", flush=True)


if __name__ == "__main__":
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with torch.cuda.stream(torch.cuda.Stream()):
        for panel in sys.argv[1:] or PANELS:
            train(panel)
    torch.cuda.synchronize()
