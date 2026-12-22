"""Paired hard-label controls and exact factorial swaps of PG / E by source action."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from common import (
    ce,
    np,
    pd,
    torch,
    DS,
    SEEDS,
    FOLDS,
    RESULT,
    original,
    targets,
    inputs,
    classes,
    steps,
    teacher_dir,
)
from run_selection import Student, logits, replay_inputs, loss, F, verify_ledger

RAW = RESULT / "fit"


def coarse(z, y):
    # Six logits, unchanged parameters. Optimize the sum of the first two probabilities.
    grouped = torch.cat((torch.logsumexp(z[:, :2], 1, keepdim=True), z[:, 2:]), dim=1)
    return F.cross_entropy(grouped, (y - 1).clamp_min(0), reduction="none")


def fit(job):
    h, seed = job
    raw, labels, people, fold, meta, test = ce.train.tensors
    ds = meta["ds"]
    path = RAW / ds / f"fold{h}_{seed}"
    if path.with_suffix(".npz").exists():
        assert path.with_suffix(".pt").exists()
        return path.name
    train = fold != h
    mask = meta["test_fold"] == h
    x, y, u = raw[train], labels[train], people[train]
    assert set(u).isdisjoint(meta["test_person"][mask])
    k = int(y.max()) + 1
    w = torch.from_numpy(ce.weights(u, y.numpy(), k).astype("float32"))
    stair = torch.from_numpy(classes(ds)[y.numpy()] == 2)
    family = w.clone()
    if k == 6:
        family[stair] *= 0.5
        np.testing.assert_allclose(family[stair].sum().item(), family[y == 2].sum().item(), rtol=1e-6)
    n = steps(ds, h)
    batches, views, states = replay_inputs(x, h, seed, n, k)
    assert batches.unique().numel() == len(y)
    arms = {}
    check = seed == SEEDS[0] and h == 0
    if check:
        arms["CE"] = None
    if k == 6:
        arms.update(dict(half=None, merged=None, both=None))
    for teacher, (pg, e) in meta[h].items():
        assert pg.shape == e.shape == (len(y), k)
        s = np.where(stair.numpy()[:, None], e, pg)
        other = np.where(stair.numpy()[:, None], pg, e)
        np.testing.assert_array_equal(s + other, pg + e)
        np.testing.assert_array_equal(s[np.arange(len(y)), y.numpy()], other[np.arange(len(y)), y.numpy()])
        arms[teacher + "_S"] = torch.from_numpy(s)
        arms[teacher + "_N"] = torch.from_numpy(other)
        if check:
            for tag, q in [("PG", pg), ("E", e)]:
                arms[teacher + "_" + tag] = torch.from_numpy(q)
    scores, saved = {}, {}
    for name, q in arms.items():
        torch.manual_seed(101 * seed + h)
        net = Student("motion", k)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600, eta_min=0.0003)
        scale = family if name in ("half", "both") else w
        for j, i in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            torch.set_rng_state(states[j])
            z = net(views[j])
            if name in ("merged", "both"):
                value = coarse(z, y[i])
                if j == 0:
                    p = torch.softmax(z.detach(), 1)
                    mass = torch.where(stair[i], p[:, :2].sum(1), p.gather(1, y[i, None]).ravel())
                    torch.testing.assert_close(value.detach(), -mass.log(), atol=1e-6, rtol=1e-6)
                obj = (value * scale[i]).sum() / scale[i].sum()
            elif q is None:
                obj = loss("CE", z, i, y, scale, {})[0]
            else:
                obj = loss("E2", z, i, y, scale, {"E2": q})[0]
            obj.backward()
            opt.step()
            sched.step()
        pred = logits(net, test[mask])
        if name == "CE" or name.endswith(("_PG", "_E")):
            teacher, tag = ("tree", "CE") if name == "CE" else name.split("_")
            ref = original(ds, h, seed, teacher)[tag]
            np.testing.assert_array_equal(pred, ref)
            print(ds, name, "exact replay", len(pred), flush=True)
        else:
            scores[name] = pred
            saved[name] = net.state_dict()
    assert all(np.isfinite(v).all() for v in scores.values())
    torch.save(saved, path.with_suffix(".pt"))
    np.savez_compressed(path.with_suffix(".npz"), **scores)
    return path.name


def main(ds):
    (RAW / ds).mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    d, raw, _, test, a, _ = inputs(ds)
    verify_ledger(d, teacher_dir(ds))
    meta = {h: targets(ds, d, h) for h in FOLDS}
    meta.update(ds=ds, test_fold=test.fold.to_numpy(), test_person=test.person.to_numpy())
    args = ce.worker_args(d.assign(**{"eval": False}), raw, meta)
    evaluation = ce.worker_args(test.assign(**{"eval": False}), a, {})[0]
    jobs = [(h, seed) for seed in SEEDS for h in FOLDS]
    print(ds, "ready", len(d), len(test), flush=True)
    with ProcessPoolExecutor(7, initializer=ce.init_workers, initargs=(*args[:-1], evaluation)) as proc:
        for i, name in enumerate(proc.map(fit, jobs), 1):
            print(ds, i, name, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    import sys

    for ds in sys.argv[1:] or DS:
        assert ds in DS
        main(ds)
