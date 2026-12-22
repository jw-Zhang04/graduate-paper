"""Shared CPU replay for the original 3-axis student and matched hard-label comparison."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from time import perf_counter

from deep_fit import HERE, OUT, FOLDS, inputs, ce, torch, F, np, pd
from run_selection import Student, replay_inputs, route_gradients, loss, logits, scores, SEEDS

BASE = HERE.parent / "selection/results/WISDM"
ORIG = HERE.parent / "wisdm_direction/results"
CE = OUT / "ce"


def data_args(meta):
    d, raw, _, test, a, _ = inputs("WISDM")
    meta["eval"] = (test.y.to_numpy(), test.person.to_numpy(), test.fold.to_numpy())
    args = ce.worker_args(d.assign(**{"eval": False}), raw, meta)
    evaluation = ce.worker_args(test.assign(**{"eval": False}), a, {})[0]
    return (*args[:-1], evaluation)


def fresh(tag, seed):
    torch.manual_seed(101 * seed + tag)
    net = Student("motion", 5)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600, eta_min=0.0003)
    return net, opt, sched


def batch(held, seed):
    raw, labels, people, fold, meta, test = ce.train.tensors
    k = ~np.isin(fold, held)
    x, y, u = raw[k], labels[k], people[k]
    assert not np.intersect1d(u, people[~k]).size
    w = torch.from_numpy(ce.weights(u, y.numpy(), 5).astype("float32"))
    tag = held[0] if len(held) == 1 else 10 + 10 * held[0] + held[1]
    order, views, states = replay_inputs(x, tag, seed, 600, 5)
    assert order.unique().numel() == len(x)
    return fresh(tag, seed), (y, w, order, views, states)


def advance(trio, stream, end, soft=None, alpha=0.5, record=False):
    net, opt, sched = trio
    y, w, order, views, states = stream
    first = sched.last_epoch
    assert (
        opt is sched.optimizer
        and first < end <= 600
        and opt.param_groups[0]["params"][0] is next(net.parameters())
    )
    gradient = None
    for j in range(first, end):
        opt.zero_grad(set_to_none=True)
        torch.set_rng_state(states[j])
        i = order[j]
        z = net(views[j])
        if soft is None:
            loss("CE", z, i, y, w, {})[0].backward()
        else:
            body, head = soft
            hard = F.cross_entropy(z, y[i], reduction="none")
            log_s = F.log_softmax(z / 2, 1)

            def total(q):
                value = (1 - alpha) * hard - 4 * alpha * (q[i] * log_s).sum(1)
                return (w[i] * value).sum() / w[i].sum()

            if body is head:
                total(body).backward()
            else:
                route_gradients(net, total(body), total(head), j == first)
        if record and j == first:
            gradient = torch.cat([p.grad.flatten() for p in net.parameters()])
        opt.step()
        sched.step()
    assert torch.isfinite(z).all()
    return gradient


def fit_ce(job):
    held, seed = job
    raw, labels, _, fold, meta, test = ce.train.tensors
    ty, tu, tf = meta["eval"]
    trio, stream = batch(held, seed)
    advance(trio, stream, 600)
    net = trio[0]
    rows = []
    for h, v in (held, held[::-1]):
        idx = tf == v
        z = logits(net, test[idx])
        for u, n, f1, nll, acc in scores(z, ty[idx], tu[idx]):
            rows.append((h, v, u, seed, n, f1, nll, acc))
    mask = np.isin(fold, held)
    np.savez_compressed(
        CE / f"pair{held[0]}{held[1]}_{seed}.npz", index=np.flatnonzero(mask), logits=logits(net, raw[mask])
    )
    return rows


def main():
    start = perf_counter()
    CE.mkdir(parents=True, exist_ok=True)
    args = data_args({})
    tasks = [(held, s) for held in combinations(FOLDS, 2) for s in SEEDS]
    rows = []
    with ProcessPoolExecutor(5, initializer=ce.init_workers, initargs=args) as pool:
        for j, step in enumerate(pool.map(fit_ce, tasks), 1):
            rows.extend(step)
            print("pair CE", j, "/", len(tasks), int(perf_counter() - start), "s", flush=True)
    key = ["h", "v", "person", "seed"]
    values = ["n", "F1", "NLL", "acc"]
    chk = pd.DataFrame(rows, columns=key + values).set_index(key).sort_index()
    old = pd.read_csv(BASE / "inner.csv.gz").query("arm=='CE'").set_index(key).sort_index()
    assert chk.index.equals(old.index)
    np.testing.assert_allclose(chk[values], old[values], rtol=0, atol=1e-9)
    chk.to_csv(CE / "replay.csv")
    print("inner validation matches", len(chk))


if __name__ == "__main__":
    main()
