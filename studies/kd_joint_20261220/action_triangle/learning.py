"""Reproduce CE/PG/E and audit a common, five-label task at four fixed readouts."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from common import RESULT, DS, FOLDS, SEEDS, steps, inputs, original, targets, classes, ce, np, pd, torch
from run_selection import Student, loss, logits, replay_inputs
from scipy.special import log_softmax

CURVES = RESULT / "learning"
WIS = classes("WISDM")
LABELS = ("walk", "run", "stairs", "stand", "sit")


def record(z, y, person, mapping):
    """Original top-1, then collapse. NLL uses the total probability of the true family."""
    yhat = z.argmax(1)
    p = mapping[yhat]
    a = mapping[y]
    lp = log_softmax(z.astype(float), axis=1)
    ll = lp[np.arange(len(y)), y].copy()
    if z.shape[1] == 6:
        ll[a == 2] = np.logaddexp(lp[a == 2, 0], lp[a == 2, 1])
    people, idx = np.unique(person, return_inverse=True)
    cm = np.bincount(idx * 25 + a * 5 + p, minlength=len(people) * 25).reshape(len(people), 5, 5)
    freq = cm.sum(2)
    assert (freq > 0).all() and cm.sum() == len(y)
    pred = cm.sum(1)
    nll = np.bincount(idx * 5 + a, weights=-ll).reshape(len(people), 5) / freq
    for j, u in enumerate(people):
        for i, label in enumerate(LABELS):
            row = 100 * cm[j, i] / freq[j, i]
            tp = cm[j, i, i]
            yield (
                u,
                label,
                freq[j, i],
                pred[j, i],
                row[i],
                100 * tp / max(1, pred[j, i]),
                200 * tp / (freq[j, i] + pred[j, i]),
                nll[j, i],
                *row,
            )
        if z.shape[1] == 6:
            for i, label in enumerate(("down", "up")):
                m = (idx == j) & (y == i)
                count = m.sum()
                hits = (yhat[m] == i).sum()
                reported = ((idx == j) & (yhat == i)).sum()
                row = np.bincount(p[m], minlength=5) * 100 / count
                yield (
                    u,
                    label,
                    count,
                    reported,
                    100 * hits / count,
                    100 * hits / max(1, reported),
                    200 * hits / (count + reported),
                    -lp[m, i].mean(),
                    *row,
                )


FIELDS = [
    "person",
    "action",
    "n",
    "reported",
    "recall",
    "precision",
    "F1",
    "NLL",
    *["to_" + x for x in LABELS],
]


def trajectory(x, y, u, data, h, seed, outer, eval_table, input_test, common):
    ds = data["ds"]
    stop = 600 if common else steps(ds, h)
    k = int(y.max()) + 1
    if common:
        assert k == 6
        y = torch.as_tensor(WIS[classes(ds)[y.numpy()]], dtype=torch.long)
        k = 5
    conv = classes("WISDM") if common else classes(ds)
    w = torch.as_tensor(ce.weights(u, y.numpy(), k).astype("float32"))
    order, aug, rng = replay_inputs(x, h, seed, 600, k)
    assert order[:300].unique().numel() == len(y)
    arms = {"five": None} if common else {"CE": None}
    if not common:
        for model, (pg, e) in data[h].items():
            for tag, q in [("PG", pg), ("E", e)]:
                name = tag if model == "tree" else "deep_" + tag
                arms[name] = torch.from_numpy(q)
    marks = {150, 300, 450, 600}
    if not common:
        marks.add(stop)
    tv, tu = eval_table
    ty = WIS[classes(ds)[tv]] if common else tv
    rows = []
    for name, q in arms.items():
        torch.manual_seed(101 * seed + h)
        net = Student("motion", k)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600, eta_min=0.0003)
        for j, i in enumerate(order, 1):
            opt.zero_grad(set_to_none=True)
            torch.set_rng_state(rng[j - 1])
            z = net(aug[j - 1])
            tag = "CE" if q is None else "E2"
            obj = loss(tag, z, i, y, w, {"E2": q})[0]
            obj.backward()
            opt.step()
            lr.step()
            if j not in marks:
                continue
            assert torch.isfinite(obj)
            held = logits(net, input_test[outer])
            if not common and j == stop:
                teacher = "deep" if name.startswith("deep_") else "tree"
                archived = original(ds, h, seed, teacher)[name.split("_")[-1]]
                np.testing.assert_array_equal(held, archived)
            prefix = (ds, h, seed, name, j, j == stop)
            rows.extend((*prefix, "held", *v) for v in record(held, ty[outer], tu[outer], conv))
            fit = logits(net, x)
            rows.extend((*prefix, "train", *v) for v in record(fit, y.numpy(), u, conv))
            if j in (stop, 600):
                if ds == "KU":
                    seen = fit
                    np.testing.assert_array_equal(tu[~outer], u)
                    np.testing.assert_array_equal(ty[~outer], y.numpy())
                else:
                    seen = logits(net, input_test[~outer])
                rows.extend((*prefix, "seen", *v) for v in record(seen, ty[~outer], tu[~outer], conv))
        if common:
            torch.save(
                dict(people=np.unique(u).tolist(), seed=seed, h=h, step=600, state=net.state_dict()),
                CURVES / ds / f"fold{h}_{seed}.pt",
            )
    return rows


def fit(job):
    h, seed = job
    raw, labels, people, fold, data, test = ce.train.tensors
    ds = data["ds"]
    path = CURVES / ds / f"fold{h}_{seed}.csv.gz"
    train = fold != h
    test_y, test_u, test_fold = data["test"]
    outer = test_fold == h
    assert set(people[train]).isdisjoint(test_u[outer])
    assert set(people[train]) == set(test_u[~outer])
    rows = []
    for common in [False] if ds == "WISDM" else [True, False]:
        rows.extend(
            trajectory(
                raw[train],
                labels[train],
                people[train],
                data,
                h,
                seed,
                outer,
                (test_y, test_u),
                test,
                common,
            )
        )
    keys = "ds h seed arm step original split".split()
    t = pd.DataFrame(rows, columns=keys + FIELDS)
    assert not t.duplicated(keys + ["person", "action"]).any()
    assert np.isfinite(t[["F1", "NLL", "recall"]]).all().all()
    ce_rows = t[(t.arm == "CE") & t.original & (t.split == "held") & t.action.isin(LABELS)]
    assert len(ce_rows) == 5 * len(set(test_u[outer]))
    np.testing.assert_array_equal(ce_rows.groupby("action").n.sum().reindex(LABELS), data["check"][h])
    t.to_csv(path, index=False)
    return path.name


def run(ds):
    start = perf_counter()
    (CURVES / ds).mkdir(parents=True, exist_ok=True)
    d, raw, _, test, acc, _ = inputs(ds)
    x = ce.worker_args(test.assign(**{"eval": False}), acc, {})[0]
    bias = np.square(x.mean(2)).sum(1) / np.square(x).mean(2).sum(1)
    assert (bias >= 0).all() and bias.max() < 1.00001
    t = test[["person", "fold", "y"]].assign(action=np.asarray(LABELS)[classes(ds)[test.y]], bias=bias)
    t.groupby(["person", "fold", "action"]).bias.mean().to_csv(CURVES / ds / "signal.csv")
    info = {h: targets(ds, d, h) for h in FOLDS}
    native = "walk run stairs sit stand" if ds == "WISDM" else "down up walk run stand sit"
    labels = pd.Series(native.split()).replace({"down": "stairs", "up": "stairs"}).to_numpy()[test.y]
    counts = pd.crosstab(test.fold, labels).reindex(columns=LABELS).to_numpy()
    np.testing.assert_array_equal(np.asarray(LABELS)[classes(ds)[test.y]], labels)
    info.update(ds=ds, test=tuple(test[c].to_numpy() for c in ("y", "person", "fold")), check=counts)
    args = ce.worker_args(d.assign(**{"eval": False}), raw, info)
    jobs = [(h, s) for s in SEEDS for h in FOLDS]
    print(ds, "learning curves", len(jobs), flush=True)
    with ProcessPoolExecutor(7, initializer=ce.init_workers, initargs=(*args[:-1], x)) as proc:
        for i, name in enumerate(proc.map(fit, jobs), 1):
            if i % 4 == 0:
                print(ds, i, name, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    import sys

    for ds in sys.argv[1:] or DS:
        assert ds in DS
        run(ds)
